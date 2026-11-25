"""Native arithmetic directly over packed learned signs and strength bytes.

CPU loading never compiles or downloads code. Release workers bundle the C++
library. Metal uses the OS shader compiler once per process and caches it.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import threading

import torch

from .acceleration import acceleration_enabled

_METAL_LIBRARY_SOURCES = {}
_METAL_SOURCE_LOCK = threading.Lock()
# TensorFold's per-SIMD-group reduction, limited to measured M1 B1 owner shapes.
_METAL_SIMDQUAD_VARIANTS = {(672, 4032): "packed_decode_simdquad4"}
_MPS_COMPILE_SHADER = getattr(getattr(torch, "mps", None), "compile_shader", None)
_MPS_SHADER_LIBRARY = getattr(torch._C, "_mps_ShaderLibrary", None)
_MPS_SHADER_KERNEL = getattr(torch._C, "_mps_MetalKernel", None)
_MPS_SHAPE_TENSOR = torch.tensor
_MPS_DISPATCH_DUMP = getattr(torch._C, "_dispatch_dump", None)
# Pinned Torch 2.10 list-of-int scalar factory: CPU empty, fixed device copy,
# then lift. This is a dispatch witness, not a first-use snapshot of plugins.
_MPS_SHAPE_OPERATORS = ("aten::empty.memory_format", "aten::to.device", "aten::to.dtype",
    "aten::to.dtype_layout", "aten::_to_copy", "aten::empty_strided", "aten::copy_",
    "aten::_copy_from", "aten::lift_fresh")
_MPS_SHAPE_DISPATCH = "4e4be4e2130c6fc62b4277798c1ae1d9aeec5508ac80705536ae9471e243fdb4"
_MPS_INLINE_SHAPE_OWNERS = frozenset(((256, 1536), (768, 256), (672, 4032), (2016, 672),
    (1024, 6144), (3072, 1024)))
_STANDARD_WIDE_CPU_I8 = True  # Qualified wide Apple-arm64 CPU tile families.
_STANDARD_DECODE_WIDTHS = frozenset((2048, 2688))
_STANDARD_CPU_ONLY_AUTO_LEAF_OUTPUTS = {1280: 3840, 1536: 1536, 3072: 1024, 3200: 3200, 3840: 1280}
_STANDARD_DECODE_TARGET = sys.platform == "darwin" and platform.machine() == "arm64" and sys.version_info[:3] == (3, 11, 9)


@lru_cache(maxsize=1)
def _library():
    directory = Path(__file__).with_name("native")
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    path = directory / ("omni_packed_kernel" + suffix)
    if not path.is_file():
        return None
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("abi") != 1 or manifest.get("file") != path.name or manifest.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("Native packed kernel integrity verification failed")
    source = Path(__file__).with_name("kernels") / "weighted_ternary.cpp"
    if source.is_file() and manifest.get("sourceSha256") != hashlib.sha256(source.read_bytes()).hexdigest():
        raise RuntimeError("Native packed CPU kernel must be rebuilt for the current source")
    library = ctypes.CDLL(str(path))
    library.omni_packed_kernel_abi.restype = ctypes.c_int
    if library.omni_packed_kernel_abi() != 1:
        raise RuntimeError("Native packed kernel ABI is incompatible")
    for name in ("omni_weighted_ternary_forward_i8", "omni_weighted_ternary_input_gradient_f32",
                 "omni_weighted_ternary_forward_i8_literal", "omni_weighted_ternary_input_gradient_f32_literal",
                 "omni_weighted_ternary_forward_f32", "omni_weighted_ternary_forward_f64"):
        function = getattr(library, name)
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        function.restype = ctypes.c_int
    if sys.platform == "darwin" and manifest.get("architecture") == "arm64":
        wide = getattr(library, "omni_weighted_ternary_forward_i8_wide", None)
        if wide is not None:
            ordinary = library.omni_weighted_ternary_forward_i8
            wide.argtypes, wide.restype = ordinary.argtypes, ctypes.c_int
            library._omni_cpu_wide_i8 = (ordinary, wide)
        combine = getattr(library, "omni_ordered_expert_pair_f32", None)
        if combine is not None:
            combine.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 5
            combine.restype = ctypes.c_int
    return library


def native_packed_kernel_available():
    return _library() is not None


@lru_cache(maxsize=1)
def standard_cpu_swiglu_descriptor():
    """Optional ABI1 pair, bound only to the attested stock Torch runtime."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    library = _library()
    if library is None:
        return None
    from .standard_cpu_swiglu_runtime import installed_swiglu_descriptor
    return installed_swiglu_descriptor(Path(__file__).parent, library, torch)


def _optional(device):
    return device.type in {"npu", "tpu", "lpu", "xpu"}


@lru_cache(maxsize=1)
def _metal_library():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return None
    source = Path(__file__).with_name("kernels").joinpath("weighted_ternary.metal").read_text(encoding="utf-8")
    library = torch.mps.compile_shader(source)
    with _METAL_SOURCE_LOCK:
        _METAL_LIBRARY_SOURCES[id(library)] = hashlib.sha256(source.encode()).hexdigest()
        while len(_METAL_LIBRARY_SOURCES) > 8:
            _METAL_LIBRARY_SOURCES.pop(next(iter(_METAL_LIBRARY_SOURCES)))
    return library


_ORIGINAL_METAL_LIBRARY = _metal_library


def _metal_simdquad_kernel(library, activity, states, width, rows, selector):
    name = _METAL_SIMDQUAD_VARIANTS.get((width, rows))
    if (name is None or type(library) is not _MPS_SHADER_LIBRARY
            or _metal_library is not _ORIGINAL_METAL_LIBRARY or torch.mps.compile_shader is not _MPS_COMPILE_SHADER
            or activity.shape[0] != 1 or not 0 < width <= 4096 or width % 4
            or states is None or activity.storage_offset() % 4 or states.storage_offset() % 4):
        return None
    from . import jsonl_span_runtime
    matrix = sys.modules.get(__package__ + ".metal_packed_i8_matrix")
    if (selector is not getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR", None)
            or not jsonl_span_runtime.matches(selector, getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR_ID", None))):
        return None
    try:
        kernel = getattr(library, name, None)
    except RuntimeError as error:
        # Torch 2.10's official Metal library reports an absent optional
        # symbol as this native error, not as AttributeError.
        if error.args == ("Failed to create function state object for: " + name,):
            return None
        raise
    if (type(kernel) is _MPS_SHADER_KERNEL and kernel.thread_execution_width == 32
            and kernel.max_threads_per_threadgroup >= 128):
        return kernel
    return None


def _check(activity, signs, states, width, rows, *, transpose=False):
    if type(width) is not int or type(rows) is not int or width < 0 or rows < 0 or activity.ndim != 2 or activity.shape[1] != (rows if transpose else width):
        raise ValueError("Native packed activity shape is invalid")
    if signs.dtype != torch.uint8 or tuple(signs.shape) != (rows, (width + 3) // 4):
        raise ValueError("Native packed sign shape or type is invalid")
    if states is not None and (states.dtype != torch.uint8 or tuple(states.shape) != (rows, width)):
        raise ValueError("Native packed connection state is invalid")
    for tensor in (activity, signs, states):
        if tensor is not None and (tensor.device != activity.device or not tensor.is_contiguous()):
            raise ValueError("Native kernel requires contiguous buffers on one device")
    if activity.device.type not in {"cpu", "mps"}:
        from .optional_packed_kernels import native_packed_capability
        if not _optional(activity.device) or native_packed_capability(activity.device, architecture="standard16") is None:
            raise NotImplementedError("Native packed kernel has no actual qualified receipt for this device")


def _metal_arguments(activity, signs, states, width, rows, validate_reserved):
    # Dispatch tiling belongs to the caller. This backend cannot index a single
    # >32-bit tensor; it must fall back to admitted CPU/accelerator tiles.
    if max(activity.numel(), signs.numel(), rows * width, activity.shape[0] * max(rows, width)) > 0xffffffff:
        raise NotImplementedError("Metal packed invocation needs smaller indexing tiles")
    if validate_reserved:
        for shift in (0, 2, 4, 6):
            if bool(((signs >> shift) & 3).eq(3).any().item()):
                raise ValueError("Native packed sign contains a reserved code")
    shape = torch.tensor([value if value < 2**31 else value - 2**32 for value in
        (width, rows, int(states is not None))], dtype=torch.int32, device=activity.device)
    return states if states is not None else signs, shape


_ORIGINAL_METAL_ARGUMENTS = _metal_arguments
_ORIGINAL_METAL_ARGUMENTS_ADDRESS = id(_metal_arguments.__code__)


def _inline_metal_shape(library, activity, signs, states, width, rows):
    """Remove only the descriptor upload, within the original 64-row launch."""
    if (rows != 64 or activity.shape[0] != 1 or states is None
            or type(library) is not _MPS_SHADER_LIBRARY or _metal_library is not _ORIGINAL_METAL_LIBRARY
            or torch.mps.compile_shader is not _MPS_COMPILE_SHADER or torch.tensor is not _MPS_SHAPE_TENSOR
            or _metal_arguments is not _ORIGINAL_METAL_ARGUMENTS
            or _MPS_DISPATCH_DUMP is None or torch._C._dispatch_dump is not _MPS_DISPATCH_DUMP):
        return None
    from .packed_collective_hooks import current_packed_row_owner
    from . import model
    owner = current_packed_row_owner()
    if (type(owner) is not model.PackedAdaptiveBitLinear or owner.training
            or (width, owner.out_features) not in _MPS_INLINE_SHAPE_OWNERS or width != owner.in_features
            or not model._metal_decode_profile()):
        return None
    from . import jsonl_span_runtime
    from .exact_prefix_reuse import _modes_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    matrix = sys.modules.get(__package__ + ".metal_packed_i8_matrix")
    selector = getattr(matrix, "maybe_dispatch_matrix_i8", None)
    if (sys.getprofile is not jsonl_span_runtime.PROFILE or sys.gettrace is not jsonl_span_runtime.TRACE
            or jsonl_span_runtime.profile() is not None or jsonl_span_runtime.trace() is not None
            or not jsonl_span_runtime.matches(_metal_arguments, _ORIGINAL_METAL_ARGUMENTS_ADDRESS)
            or selector is None or selector is not getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR", None)
            or not jsonl_span_runtime.matches(selector, getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR_ID", None))
            or gc.callbacks or not _modes_clear() or torch.autograd._profiler_enabled()
            or torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
            or not ordinary_native_observers_qualified()
            or any(type(value) is not torch.Tensor or value.is_conj() or value.is_neg()
                   for value in (activity, signs, states))):
        return None
    # Every preceding row retains its original library/contact boundaries;
    # a late observer can still register a different factory for this row.
    if hashlib.sha256("".join(map(_MPS_DISPATCH_DUMP, _MPS_SHAPE_OPERATORS)).encode()).hexdigest() != _MPS_SHAPE_DISPATCH:
        return None
    try:
        kernel = library.packed_i8_inline_shape
    except (AttributeError, RuntimeError) as error:
        if isinstance(error, RuntimeError) and error.args != (
                "Failed to create function state object for: packed_i8_inline_shape",):
            raise
        return None
    return kernel if type(kernel) is _MPS_SHADER_KERNEL else None


def _finish(code):
    if code == 1:
        raise ValueError("Native packed sign contains a reserved code")
    if code:
        raise ValueError("Native packed kernel rejected its dimensions")


def packed_forward_i8(activity, signs, states, width, rows, *, validate_reserved=True, _audited_row_block=None,
                      _grouped_decode=False, _cpu_only_auto_leaf=False):
    _check(activity, signs, states, width, rows)
    if activity.dtype != torch.int8:
        raise ValueError("Native packed forward requires int8 activations")
    accelerated = acceleration_enabled()
    if _audited_row_block is not None and (type(_audited_row_block) is not int or _audited_row_block != 64
            or activity.device.type != "mps" or not 1 <= activity.shape[0] <= 7 or validate_reserved is not False):
        raise ValueError("audited Metal grouping requires its exact original integer row-block contract")
    if _audited_row_block is not None:
        if not accelerated:
            raise NotImplementedError("audited Metal grouping requires acceleration")
        from . import jsonl_span_runtime
        matrix = sys.modules.get(__package__ + ".metal_packed_i8_matrix")
        # Do not import the selector or allocate the grouped output on a
        # refusal. The first literal block still owns its original imports.
        selector = getattr(matrix, "maybe_dispatch_matrix_i8", None)
        if (selector is None or selector is not getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR", None)
                or not jsonl_span_runtime.matches(selector, getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR_ID", None))):
            raise NotImplementedError("audited Metal grouping needs its original loaded matrix selection boundary")
    if _optional(activity.device):
        from .optional_packed_kernels import packed_i8_limbs, validate_packed_streams
        if validate_reserved: validate_packed_streams(signs, states, codec="standard16", width=width, rows=rows)
        result = packed_i8_limbs(activity, signs, states, codec="standard16", width=width, rows=rows)
        return result.contiguous().view(torch.int64).reshape(activity.shape[0], rows)
    if activity.device.type == "mps":
        library = _metal_library()
        if library is None:
            raise NotImplementedError("Native packed Metal kernel is unavailable")
        inline_shape = (_inline_metal_shape(library, activity, signs, states, width, rows)
                        if accelerated and validate_reserved is False and _audited_row_block is None and _grouped_decode is False else None)
        state_buffer, shape = ((states, (width, rows, 1)) if inline_shape is not None else
            _metal_arguments(activity, signs, states, width, rows, validate_reserved))
        output = torch.empty((activity.shape[0], rows), dtype=torch.int64, device=activity.device)
        if output.numel():
            if not accelerated:
                library.packed_forward_i8_literal(output, activity, signs, state_buffer, shape,
                    threads=output.numel() * 128, group_size=128)
                return output
            from .metal_packed_i8_matrix import maybe_dispatch_matrix_i8

            def ordinary():
                if inline_shape is not None:
                    inline_shape(output, activity, signs, state_buffer, shape, arg_casts="int32",
                                 threads=output.numel() * 128, group_size=128)
                    return
                if (_grouped_decode is True and _audited_row_block is None
                        and (width, rows) in _METAL_SIMDQUAD_VARIANTS):
                    kernel = _metal_simdquad_kernel(library, activity, states, width, rows, maybe_dispatch_matrix_i8)
                    if kernel is not None:
                        kernel(output, activity, signs, state_buffer, shape,
                               threads=((rows + 3) // 4) * 128, group_size=128)
                        return
                library.packed_forward_i8(output, activity, signs, state_buffer, shape,
                    threads=output.numel() * 128, group_size=128)

            if _audited_row_block is None:
                if not maybe_dispatch_matrix_i8(output, activity, signs, states, width, rows,
                        ordinary=ordinary, ordinary_identity=id(library),
                        ordinary_source_sha=_METAL_LIBRARY_SOURCES.get(id(library)), codec="standard16"):
                    ordinary()
            else:
                # The stock selector cannot calibrate fewer than eight
                # samples. Still perform its original library binding
                # lookups for every would-be block: id() is auditable and
                # an original Stop here must not disappear in the group.
                binding = None
                for start in range(0, rows, _audited_row_block):
                    current = _metal_library() if start else library
                    stamp = id(current), _METAL_LIBRARY_SOURCES.get(id(current))
                    if current is not library or binding is not None and stamp != binding:
                        raise RuntimeError("audited Metal projection lost its original row-block binding")
                    binding = stamp
                if not maybe_dispatch_matrix_i8(output, activity, signs, states, width, rows,
                        ordinary=ordinary, ordinary_identity=binding[0],
                        ordinary_source_sha=binding[1], codec="standard16"):
                    ordinary()
        return output
    library = _library()
    if library is None:
        raise RuntimeError("Native packed CPU kernel is not built")
    output = torch.empty((activity.shape[0], rows), dtype=torch.int64, device="cpu")
    if (accelerated and _STANDARD_DECODE_TARGET and rows == 64 and activity.shape[0] == 1
            and (width in _STANDARD_DECODE_WIDTHS
                or (_cpu_only_auto_leaf is True and width in _STANDARD_CPU_ONLY_AUTO_LEAF_OUTPUTS))):
        from .standard_cpu_tiled_i8 import decode_i8_into
        if (decode_i8_into(output, activity, signs, states, width, reject_errcheck=True)
                if _cpu_only_auto_leaf is True else decode_i8_into(output, activity, signs, states, width)):
            return output
    if accelerated and _STANDARD_WIDE_CPU_I8 and width >= 4096 and rows == 64 and activity.shape[0] in (1, 4, 8):
        pair = getattr(library, "_omni_cpu_wide_i8", None)
        if pair is not None and pair[0] is library.omni_weighted_ternary_forward_i8:
            from .trusted_backend_extensions import ordinary_native_observers_qualified
            if ordinary_native_observers_qualified():
                _finish(pair[1](activity.data_ptr(), signs.data_ptr(),
                    states.data_ptr() if states is not None else None,
                    activity.shape[0], width, rows, output.data_ptr()))
                return output
    function = (library.omni_weighted_ternary_forward_i8 if accelerated
                else library.omni_weighted_ternary_forward_i8_literal)
    _finish(function(activity.data_ptr(), signs.data_ptr(),
        states.data_ptr() if states is not None else None,
        activity.shape[0], width, rows, output.data_ptr()))
    return output


_ORIGINAL_STANDARD_I8_OPERATOR = packed_forward_i8
_ORIGINAL_STANDARD_I8_CODE = packed_forward_i8.__code__


def is_original_standard_i8_operator(function):
    """Closed pure primitive only, not an extension with the same name.

    Retain both references before a trusted backend add-on can replace the
    public symbol or modify its code in place. This is a routing contract,
    not a security boundary against intentionally unrestricted Python code.
    """
    return function is _ORIGINAL_STANDARD_I8_OPERATOR and function.__code__ is _ORIGINAL_STANDARD_I8_CODE


def packed_input_gradient_f32(gradient, signs, states, width, rows, *, validate_reserved=True):
    _check(gradient, signs, states, width, rows, transpose=True)
    if gradient.dtype != torch.float32:
        raise ValueError("Native packed input gradient requires float32 activity")
    if _optional(gradient.device):
        from .optional_packed_kernels import packed_float_input_gradient, validate_packed_streams
        if validate_reserved: validate_packed_streams(signs, states, codec="standard16", width=width, rows=rows)
        return packed_float_input_gradient(gradient, signs, states, codec="standard16", width=width, rows=rows)
    if gradient.device.type == "mps":
        library = _metal_library()
        if library is None:
            raise NotImplementedError("Native packed Metal kernel is unavailable")
        state_buffer, shape = _metal_arguments(gradient, signs, states, width, rows, validate_reserved)
        output = torch.empty((gradient.shape[0], width), dtype=torch.float32, device=gradient.device)
        if output.numel():
            library.packed_input_gradient_f32(output, gradient, signs, state_buffer, shape, threads=output.numel())
        return output
    library = _library()
    if library is None:
        raise RuntimeError("Native packed CPU kernel is not built")
    output = torch.empty((gradient.shape[0], width), dtype=torch.float32, device="cpu")
    function = (library.omni_weighted_ternary_input_gradient_f32 if acceleration_enabled()
                else library.omni_weighted_ternary_input_gradient_f32_literal)
    _finish(function(gradient.data_ptr(), signs.data_ptr(),
        states.data_ptr() if states is not None else None,
        gradient.shape[0], width, rows, output.data_ptr()))
    return output


def packed_forward_float(activity, signs, states, width, rows, *, validate_reserved=True):
    """Direct packed weighted forward without quantizing floating activity.

    Float64 stays float64 on CPU. Half/bfloat16 values promote exactly to
    float32 for arithmetic and return in their original dtype; no learned
    signs/gains are expanded into a floating matrix. The router's existing
    CPU-backed tile traversal decides placement and admission, not this ABI.
    """
    _check(activity, signs, states, width, rows)
    if activity.dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
        raise ValueError("Native packed floating forward requires floating activity")
    if not bool(torch.isfinite(activity).all()):
        raise ValueError("Native packed floating activity must be finite")
    original_dtype = activity.dtype
    if _optional(activity.device):
        from .optional_packed_kernels import packed_float_forward, validate_packed_streams
        if activity.dtype == torch.float64:
            raise NotImplementedError("optional packed device does not silently replace float64 activity precision")
        if validate_reserved: validate_packed_streams(signs, states, codec="standard16", width=width, rows=rows)
        return packed_float_forward(activity.float(), signs, states, codec="standard16", width=width, rows=rows).to(dtype=original_dtype)
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    values = activity.to(dtype=compute_dtype)
    if activity.device.type == "mps":
        if compute_dtype != torch.float32:
            raise NotImplementedError("Metal packed floating forward does not support float64")
        library = _metal_library()
        if library is None:
            raise NotImplementedError("Native packed Metal kernel is unavailable")
        state_buffer, shape = _metal_arguments(values, signs, states, width, rows, validate_reserved)
        output = torch.empty((values.shape[0], rows), dtype=torch.float32, device=values.device)
        if output.numel():
            library.packed_forward_f32(output, values, signs, state_buffer, shape, threads=output.numel())
        return output.to(dtype=original_dtype)
    library = _library()
    if library is None:
        raise RuntimeError("Native packed CPU kernel is not built")
    output = torch.empty((values.shape[0], rows), dtype=compute_dtype, device="cpu")
    function = library.omni_weighted_ternary_forward_f64 if compute_dtype == torch.float64 else library.omni_weighted_ternary_forward_f32
    _finish(function(values.data_ptr(), signs.data_ptr(), states.data_ptr() if states is not None else None,
                     values.shape[0], width, rows, output.data_ptr()))
    return output.to(dtype=original_dtype)


_ORIGINAL_STANDARD_FLOAT_OPERATORS = {
    function: function.__code__ for function in (packed_forward_float, packed_input_gradient_f32)
}


def is_original_standard_operator(function):
    return is_original_standard_i8_operator(function) or (
        any(function is original and getattr(function, "__code__", None) is code
            for original, code in _ORIGINAL_STANDARD_FLOAT_OPERATORS.items()))

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

