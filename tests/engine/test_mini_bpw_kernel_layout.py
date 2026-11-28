import ctypes
import struct

from omni_core.mini_cuda_packed_runtime import mini_cuda_allocation
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.mini_metal_packed_runtime import _arena_counts
from omni_core.mini_native_kernel import _MiniCpuKernel


def test_grouped_mini_projects_through_expanded_native_abi_without_changing_saved_bytes():
    layout = MiniLayout(8, 8, (2,), scale_group=4)
    packed = pack_payload(layout, (MiniPath((1., 2.), (3., 4.), (5., 6.), (1,) * 16, (-1,) * 16),))
    assert len(packed) == 16
    expected_abi = struct.pack("<18e", *([1.] * 4 + [2.] * 4 + [3.] * 4 + [4.] * 4 + [5., 6.]))
    expected_abi += b"\xff\xff\0\0"
    transport = PackedMiniProjection(layout, packed)
    assert mini_cuda_allocation(transport, 1).packed_bytes == len(expected_abi)
    assert _arena_counts(layout, 1)[1] == len(expected_abi)

    def native(data, size, *_args):
        assert ctypes.string_at(data, size) == expected_abi
        return 0

    assert _MiniCpuKernel(object(), native, ("fixture",)).project(layout, packed, ((0.,) * 8,)) == ((0.,) * 8,)
    assert transport.payload == packed
