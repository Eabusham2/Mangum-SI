import ctypes as C
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.mini_optional_projection import project_exact_digits
from omni_core.mini_vulkan_direct import BUFFER_BYTES, WINDOW_BYTES, VulkanSession, _Device, _query, direct_artifact


def test_vulkan_integer_callback_preserves_packed_rows_ordered_rounding_and_signed_zero():
    layout = MiniLayout(3, 5, (2,))
    source = PackedMiniProjection(layout, pack_payload(layout, (
        MiniPath((1., -2., .25), (.5, -1., 2., .125, 1.), (.75, .25),
                 (1, -1, 1, 1, -1, -1), (-1, 1, 1, -1, 1, 1, 1, -1, -1, 1)),
    )))
    rows = ((1.5, -.25, 3., -7., 2.), (-0., .125, -2., 1., -8.),
            (2.**53, 1., 2.**53, .5, 0.), (-0., 0., -0., 0., -0.))
    factor_shapes = []

    def integer_oracle(activity, packed, count):
        # Host reference for the signed GPU integer ABI (not an actual GPU).
        factor_shapes.append((activity.shape[1], count))
        assert activity.dtype == np.int64 and activity.flags.c_contiguous
        width = activity.shape[1]
        assert len(packed) == (width * count + 7) // 8
        return np.array([[sum(int(sample[column]) *
            (1 if packed[(row * width + column) // 8] >> ((row * width + column) % 8) & 1 else -1)
            for column in range(width)) for row in range(count)] for sample in activity], dtype=np.int64)

    actual = project_exact_digits(source, rows, None, None, packed_product=integer_oracle)
    expected = tuple(source.forward(row) for row in rows)
    assert b"".join(struct.pack("<3d", *row) for row in actual) == b"".join(
        struct.pack("<3d", *row) for row in expected)
    assert factor_shapes == [(5, 2), (2, 3)]


@pytest.mark.parametrize("lost_ack", [False, True])
def test_vulkan_retirement_never_releases_pending_ram_or_device_budget(lost_ack):
    events = []

    def destroy(_handle):
        events.append("destroy")
        if lost_ack:
            raise OSError("native destroy did not return")
        return 5 if len(events) == 1 else 0

    artifact = SimpleNamespace(functions=lambda: (None,) * 5 + (destroy,))
    payer = SimpleNamespace(_shared_ledger_instance=None, shared_resource_owner_id="mini-test")
    session = VulkanSession(payer, {"execution_device": "vulkan:" + "a" * 32}, artifact)
    session.handle, session.ready = C.c_void_p(27111), True
    session.lease = SimpleNamespace(release=lambda: events.append("release-device"))
    session.ram = SimpleNamespace(release=lambda: events.append("release-ram"))

    with pytest.raises((OSError, RuntimeError)):
        session.close()
    assert events == ["destroy"]
    assert session.handle.value == 27111
    if lost_ack:
        with pytest.raises(RuntimeError):
            session.close()
        assert events == ["destroy"]
    else:
        session.close()
        assert events == ["destroy", "destroy", "release-device", "release-ram"]
        assert session.handle.value is None


def test_actual_vulkan_integer_shader_spans_sample_sign_and_column_tile_boundaries():
    identity = os.environ.get("OMNI_TEST_MINI_VULKAN_DEVICE")
    if identity is None:
        pytest.skip("requires an explicit physical Vulkan UUID with the normally built Mini shim")
    assert identity.startswith("vulkan:") and len(identity) == 39
    artifact = direct_artifact()
    assert artifact is not None, "the current packaged Mini Vulkan ABI and trusted system loader must be present"
    (device,) = _query(artifact, bytes.fromhex(identity[7:]))
    assert device.identifier == identity and device.room >= WINDOW_BYTES
    _query_call, create, inspect, project, allocated, destroy = artifact.functions()
    handle, shader = C.c_void_p(), (C.c_uint32 * (len(artifact.shader) // 4)).from_buffer_copy(artifact.shader)
    assert create(C.c_char_p(artifact.loader), shader, C.sizeof(shader), C.byref(device), WINDOW_BYTES, C.byref(handle)) == 0
    assert handle.value
    try:
        actual, arena = _Device(), C.c_uint64()
        assert inspect(handle, C.byref(actual)) == 0 and actual.identity == device.identity
        assert allocated(handle, C.byref(arena)) == 0 and 0 < arena.value <= BUFFER_BYTES
        # Unaligned sign rows, 64-bit carries, and one extra sample, width and row
        # tile. Neither the CPU oracle nor the fence uses a brain or checkpoint.
        width, rows, samples = 515, 259, 9
        rng = np.random.default_rng(93)
        values = rng.integers(-2**42, 2**42, (samples, width), dtype=np.int64)
        dense = rng.integers(0, 2, (rows, width), dtype=np.int8)
        signs = np.packbits(dense.reshape(-1), bitorder="little").tobytes()
        output = np.empty((samples, rows), dtype=np.int64)
        assert project(handle, values.ctypes.data, C.c_char_p(signs), len(signs), samples, width, rows,
            output.ctypes.data, None, None) == 0
        assert np.array_equal(output, values @ (dense.astype(np.int64).T * 2 - 1))
        values[0, 0] = 2**53  # Native also enforces the FP64-prefix proof bound.
        assert project(handle, values.ctypes.data, C.c_char_p(signs), len(signs), samples, width, rows,
            output.ctypes.data, None, None) == 1
    finally:
        assert destroy(handle) == 0, "do not release a native fixture with an unresolved fence"
