"""Borrow the exact CUDA transport for the original format-8 routing forward."""
from .mini_connected_cuda_acceleration import _CudaChatForward
from .mini_cuda_packed_runtime import mini_cuda_packaged_candidate_present
from .mini_cuda_direct import DirectCudaForward, direct_artifact
from .mini_native_kernel import _MiniCpuKernel, installed_mini_cpu_kernel
from .mini_solo_metal_acceleration import _LiveForward


class _SoloCudaForward(_LiveForward, _CudaChatForward):
    # Preserve the solo source/comparator and reuse only the CUDA window,
    # arithmetic, reservation, and program identity from the connected path.
    pass


class _SoloDirectCudaForward(DirectCudaForward, _SoloCudaForward):
    pass


def solo_cuda_forward_type():
    return _SoloDirectCudaForward if direct_artifact() is not None else _SoloCudaForward


def mini_solo_cuda_chat_available():
    """This launched Worker can attempt qualification; not a speed decision."""
    return mini_cuda_packaged_candidate_present() and type(installed_mini_cpu_kernel()) is _MiniCpuKernel
