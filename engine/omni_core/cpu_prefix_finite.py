"""Optional verified-leaf CPU finite check, bound only at stock startup."""
from __future__ import annotations

from functools import partial
import gc
import sys
import threading

from . import jsonl_span_runtime as observer
from . import trusted_backend_extensions as extensions


_LOW, _HIGH = 4 << 20, 16 << 20
_TORCH_REVISION = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_observers = extensions.ordinary_native_observers_qualified
_observer_address = id(_observers.__code__)
_gc_count, _gc_threshold = partial(gc.get_count), partial(gc.get_threshold)
_binding = None


def initialize_at_worker_startup():
    """Bind Darwin arm64's two-word fenv_t before any request is processed."""
    global _binding
    if _binding is not None:
        return True
    if (sys.platform != "darwin" or sys.version_info[:3] != (3, 11, 9)
            or not observer.configured() or threading.current_thread() is not threading.main_thread()
            or sys.getprofile is not observer.PROFILE or sys.gettrace is not observer.TRACE
            or observer.profile() is not None or observer.trace() is not None or not _observers()):
        return False
    from os import uname
    if uname().machine != "arm64":
        return False
    try:
        import ctypes
        import numpy
        import torch
        if (torch.__version__ != "2.10.0" or torch.version.git_version != _TORCH_REVISION
                or numpy.__version__ != "2.2.6"):
            return False
        library = ctypes.PyDLL("/usr/lib/libSystem.B.dylib")
        get, put = library["fegetenv"], library["fesetenv"]
        arguments = (ctypes.c_void_p,)
        for method in (get, put):
            method.argtypes, method.restype = arguments, ctypes.c_int
        buffer = ctypes.c_uint64 * 2
        initial = buffer()
        if get(initial):
            return False
        core = torch._C
        guards = tuple((name, getattr(core, name)) for name in
            ("_len_torch_dispatch_stack", "_len_torch_function_stack", "_are_functorch_transforms_active",
             "_dispatch_tls_is_dispatch_key_included", "is_autocast_enabled"))
        operators = ("aten::isfinite", "aten::eq.Tensor", "aten::ne.Scalar", "aten::abs", "aten::mul.Tensor", "aten::all")
        dump = core._dispatch_dump_table
        tables = tuple((operator, dump(operator)) for operator in operators)
        _binding = (torch, numpy, core, torch.Tensor, torch.Tensor.numpy, torch.Tensor.all, torch.isfinite,
            numpy.isfinite, numpy.ndarray, numpy.ndarray.all, arguments, get, put, ctypes.c_int, buffer,
            guards, core.DispatchKey.PreDispatch, torch.autograd._profiler_enabled, dump, tables)
    except InterruptedError:
        raise
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError, MemoryError):
        return False
    return True


def prove_finite(value, size):
    """True certifies a finite FP32 leaf; every refusal uses the literal check."""
    binding = _binding
    if (binding is None or size < _LOW or size > _HIGH
            or sys.getprofile is not observer.PROFILE or sys.gettrace is not observer.TRACE
            or observer.profile() is not None or observer.trace() is not None or gc.callbacks
            or _gc_threshold()[0] - _gc_count()[0] < 128
            or extensions.ordinary_native_observers_qualified is not _observers
            or not observer.matches(_observers, _observer_address) or not _observers()):
        return False
    (torch, numpy, core, tensor, to_numpy, torch_all, torch_finite, finite, array, numpy_all,
        arguments, get, put, result_type, buffer, guards, pre, profiler, dump, tables) = binding
    if (sys.modules.get("torch") is not torch or sys.modules.get("numpy") is not numpy or torch._C is not core
            or type(value) is not tensor or torch.Tensor is not tensor or tensor.numpy is not to_numpy
            or tensor.all is not torch_all or torch.isfinite is not torch_finite
            or numpy.isfinite is not finite or numpy.ndarray is not array or array.all is not numpy_all
            or torch.autograd._profiler_enabled is not profiler or profiler()
            or any(getattr(core, name, None) is not method for name, method in guards)
            or guards[0][1]() or guards[1][1]() or guards[2][1]() or guards[3][1](pre)
            or torch.is_autocast_enabled is not guards[4][1] or guards[4][1]("cpu")
            or value.dtype is not torch.float32 or value.device.type != "cpu"
            or value.requires_grad or not value.is_contiguous()
            or get.argtypes is not arguments or put.argtypes is not arguments
            or get.restype is not result_type or put.restype is not result_type
            or get.errcheck is not None or put.errcheck is not None
            or core._dispatch_dump_table is not dump or any(dump(operator) != table for operator, table in tables)):
        return False
    try:
        environment = buffer()
    except MemoryError:
        return False
    if get(environment) or environment[1] != 0:
        return False
    try:
        # NumPy's vector finite reduction can clear incoming sticky flags.
        # With default FPCR the stock finite-only comparisons add none.
        # Uncertified inputs run the original PyTorch check after restoration,
        # preserving the original signaling-NaN/exception behavior.
        return bool(numpy_all(finite(to_numpy(value))))
    except (RuntimeError, TypeError, ValueError, MemoryError):
        return False
    finally:
        if put(environment):
            raise RuntimeError("cannot restore the authenticated CPU floating-point environment")
