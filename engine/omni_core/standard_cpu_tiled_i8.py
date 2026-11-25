"""Admitted temporary tiles for the existing Standard CPU packed projection."""
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import gc
from pathlib import Path
import platform
import sys
from types import MethodType

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from . import packed_native_kernel as _stock
from .execution_instrumentation import callback_code_tree, python_callbacks_clear
from .packed_collective_hooks import current_packed_row_owner
from .packed_native_kernel import _check, is_original_standard_i8_operator
from .shared_resource_ledger import SharedAllocationLease, SharedQuotaPause, SharedResourceLedger
from .trusted_backend_extensions import ordinary_native_observers_qualified


_FILE = "omni_standard_cpu_tiled_i8.dylib"
_SCRATCH = 425984
_WORKSPACE_PURPOSE = "Standard CPU tiled projection workspace"
_RAM_LEDGER_RESERVE = SharedResourceLedger.reserve
_RAM_LEDGER_RESERVE_CODE = _RAM_LEDGER_RESERVE.__code__
_RAM_LEDGER_RESERVE_ADDRESS = id(_RAM_LEDGER_RESERVE_CODE)
_DECODE_MAX_PANEL_ROWS = 4096  # Existing ABI1 limit per native call.
_GEOMETRIES = frozenset(((128, 256), (128, 512), (256, 128), (256, 256), (256, 512), (512, 256)))
# Full measured wide owners; the native panel is still one 64-row tile.
_GEOMETRIES_WIDE_4096 = frozenset(((64, 2048), (64, 4096), (64, 12288), (96, 2048), (96, 4096), (96, 12288),
    (128, 2048), (128, 4096), (128, 8192), (128, 12288), (256, 4096)))
# These full native owners amortized the same workspace on the pinned M1.
# The 128-row control lost; do not offer it the scratch reservation.
_GEOMETRIES_2048 = frozenset(((64, 2048), (64, 6144), (96, 2048), (96, 6144),
    (128, 512), (128, 2048), (128, 6144), (256, 2048)))
_TORCH = (torch.empty, torch.Tensor.data_ptr, torch.Tensor, torch._C._are_functorch_transforms_active)
_TENSOR_IS_INFERENCE = torch.Tensor.is_inference
_STOCK_LOADER = _stock._library
_PROFILE, _TRACE = sys.getprofile, sys.gettrace
_CPU_DUMP = getattr(torch._C, "_dispatch_dump_table", None)
_CPU_DECODE_ROWS = (
    ("aten::slice.Tensor", "RegisterCompositeExplicitAutograd_0.cpp:10288 [default backend kernel]"),
    ("aten::as_strided", "RegisterCPU_0.cpp:1823 [kernel]"),
    ("aten::empty.memory_format", "RegisterCPU_1.cpp:2515 [kernel]"),
    ("aten::cat", "RegisterCPU_1.cpp:2236 [kernel]"),
)


def qualified_geometry(activity, width, rows):
    if width == 4096 and activity.device.type == "cpu":
        geometry = activity.shape[0], rows
        return geometry in _GEOMETRIES or geometry in _GEOMETRIES_WIDE_4096
    return width == 2048 and activity.device.type == "cpu" and (activity.shape[0], rows) in _GEOMETRIES_2048


@lru_cache(maxsize=1)
def _runtime():
    if (sys.platform != "darwin" or sys.version_info[:3] != (3, 11, 9)
            or sys.implementation.name != "cpython" or platform.machine() != "arm64"
            or torch.__version__ != "2.10.0" or platform.mac_ver()[0] != "26.3"):
        return None
    from .execution_compatibility import _darwin_hardware_value
    if _darwin_hardware_value("machdep.cpu.brand_string") != "Apple M1":
        return None
    path = Path(__file__).with_name(_FILE)
    if path.is_symlink() or not path.is_file():
        return None
    try:
        library = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
        abi, size, call = (library.omni_standard_cpu_tiled_i8_abi, library.omni_standard_cpu_tiled_i8_scratch,
            library.omni_standard_cpu_tiled_i8_forward)
        abi.argtypes, abi.restype = [], ctypes.c_int
        size.argtypes, size.restype = [], ctypes.c_size_t
        if abi() != 1 or size() != _SCRATCH:
            return None
        signature = (ctypes.c_void_p,) * 3 + (ctypes.c_int64,) * 3 + (ctypes.c_void_p,) * 2
        call.argtypes, call.restype = signature, ctypes.c_int
        return library, call, signature
    except (OSError, AttributeError):
        return None


def _quiet():
    return (not gc.callbacks and ordinary_native_observers_qualified() and python_callbacks_clear(_CODES)
        and torch.empty is _TORCH[0] and torch.Tensor.data_ptr is _TORCH[1] and torch.Tensor is _TORCH[2]
        and torch._C._are_functorch_transforms_active is _TORCH[3] and not _TORCH[3]()
        and not torch.is_grad_enabled() and _get_current_dispatch_mode() is None
        and not torch.jit.is_tracing() and not torch.jit.is_scripting() and not torch.compiler.is_compiling()
        and not torch.overrides._get_current_function_mode_stack())


@lru_cache(maxsize=1)
def _decode_runtime():
    runtime = _runtime()
    if runtime is None:
        return None
    library = runtime[0]
    call = getattr(library, "omni_standard_cpu_decode_i8", None)
    if call is None:
        return None  # Older optional images still support their prefill ABI.
    signature = runtime[2][:-1]
    call.argtypes, call.restype = signature, ctypes.c_int
    return library, call, signature


def decode_i8_into(output, activity, signs, states, width, *, reject_errcheck=False):
    """Use the ordinary result buffer; do not allocate decode scratch."""
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return False
    owner = current_packed_row_owner()
    # Very small owners do not recover the dispatch cost. A narrower
    # crossover was not repeatable at 2688 inputs.
    minimum_rows = 512 if width == 2048 else 1024
    if (owner is None or getattr(owner, "training", True) or getattr(owner, "in_features", None) != width
            or not minimum_rows <= getattr(owner, "out_features", 0) <= 8192):
        return False
    if (sys.getprofile is not _PROFILE or sys.gettrace is not _TRACE
            or _PROFILE() is not None or _TRACE() is not None):
        return False
    runtime = _decode_runtime()
    if runtime is None:
        return False
    if (type(activity) is not _TORCH[2] or type(output) is not _TORCH[2] or type(signs) is not _TORCH[2]
            or states is not None and type(states) is not _TORCH[2] or not _quiet()):
        return False
    library, call, signature = runtime
    if (vars(library).get("omni_standard_cpu_decode_i8") is not call
            or tuple(call.argtypes or ()) != signature or call.restype is not ctypes.c_int
            or (reject_errcheck and call.errcheck is not None)):
        return False
    status = call(activity.data_ptr(), signs.data_ptr(), None if states is None else states.data_ptr(),
        1, width, 64, output.data_ptr())
    if status == 10:
        return False
    if status:
        raise RuntimeError("Standard CPU decode kernel reported an unknown status")
    return True


def _stock_grouped_decode_dispatch():
    if _CPU_DUMP is None or torch._C._dispatch_dump_table is not _CPU_DUMP:
        return False
    return all(any(line.startswith("CPU: registered at ") and line.endswith("/" + row)
        for line in _CPU_DUMP(name).splitlines()) for name, row in _CPU_DECODE_ROWS)


def grouped_decode_i8(activity, signs, states, owner, width, rows):
    """One already-governed result for a verified contact-free CPU owner."""
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    from . import model, jsonl_span_runtime
    from .native_core_paging import NativeCorePager
    from .offload import ResourcePolicy
    from .packed_connections import PooledParallelConnections

    if (type(owner) is not model.PackedAdaptiveBitLinear or not _quiet() or torch.autograd._profiler_enabled()
            or any(type(t) is not _TORCH[2] for t in (activity, signs, states))
            or activity.shape != (1, width) or activity.dtype != torch.int8
            or activity.device.type != "cpu" or owner.in_features != width or owner.out_features != rows
            or (torch.Tensor, torch.tensor, torch.empty, torch.cat, torch.Tensor.__getitem__) != model._METAL_DECODE_TORCH):
        return None
    pager = owner._native_core_pager
    policy = pager.shared_resource_policy if type(pager) is NativeCorePager else None
    quiet_projection = (width, rows) in model._CPU_GROUPED_DECODE_QUIET_GEOMETRIES
    panels = rows > _DECODE_MAX_PANEL_ROWS
    if panels and (not quiet_projection or not 64 <= width <= 8192 or width % 64
            or rows > 3 * _DECODE_MAX_PANEL_ROWS or torch.Tensor.is_inference is not _TENSOR_IS_INFERENCE
            or _TENSOR_IS_INFERENCE(signs) or _TENSOR_IS_INFERENCE(states)):
        return None
    if type(policy) is not ResourcePolicy or not _direct(owner, pager, policy, quiet_projection=quiet_projection):
        return None
    registered = pager._owners.get(owner)
    parallel = owner.parallel_connections
    if (registered is None or not registered.loaded or registered.pins <= 0
            or registered.device not in (None, activity.device)
            or owner._buffers.get("_packed_forward_weight") is not signs
            or owner._buffers.get("_connection_state") is not states
            or type(parallel) is not PooledParallelConnections or type(parallel._by_bucket) is not dict or parallel._by_bucket
            or "iter_parallel_connection_records" in vars(owner) or "iter_records" in vars(parallel) or "_geometry" in vars(parallel)):
        return None
    # Shared definition witnesses cover the exact empty contact iterator and
    # original stock projection, as on the grouped Metal decode lane.
    definitions = model._METAL_DECODE_DEFINITIONS
    if (getattr(model.PackedAdaptiveBitLinear, "iter_parallel_connection_records") is not definitions[1][2]
            or any(getattr(namespace, name) is not fn or not jsonl_span_runtime.matches(fn, address)
                for namespace, name, fn, _code, address in definitions[:4])):
        return None
    binding = _decode_runtime()
    try:
        stock = binding is not None and _STOCK_LOADER() is not None
    except RuntimeError:
        stock = False
    if not stock or not _stock_grouped_decode_dispatch():
        return None
    library, call, signature = binding
    if (vars(library).get("omni_standard_cpu_decode_i8") is not call
            or tuple(call.argtypes or ()) != signature or call.restype is not ctypes.c_int
            or (panels and call.errcheck is not None)):
        return None
    _check(activity, signs, states, width, rows)
    try:
        output = torch.empty((1, rows), dtype=torch.int64, device="cpu")
    except (MemoryError, torch.OutOfMemoryError):
        return None  # Let the original small-output tiles attempt allocation.
    if (not _quiet() or not _direct(owner, pager, policy, quiet_projection=quiet_projection) or parallel._by_bucket
            or owner._buffers.get("_packed_forward_weight") is not signs or owner._buffers.get("_connection_state") is not states):
        return None
    if panels:
        # Partition rows, never sums. The same governed signed64 buffer is
        # private until all panels succeed, including on a later refusal.
        activity_ptr, signs_ptr, states_ptr, output_ptr = (
            activity.data_ptr(), signs.data_ptr(), states.data_ptr(), output.data_ptr())
        source_versions = signs._version, states._version
        sign_stride = width // 4
        for row in range(0, rows, _DECODE_MAX_PANEL_ROWS):
            if call.errcheck is not None:
                return None
            if row and (not _quiet() or not _direct(owner, pager, policy, quiet_projection=True)
                    or owner.parallel_connections is not parallel or parallel._by_bucket
                    or owner._buffers.get("_packed_forward_weight") is not signs
                    or owner._buffers.get("_connection_state") is not states
                    or vars(library).get("omni_standard_cpu_decode_i8") is not call
                    or tuple(call.argtypes or ()) != signature or call.restype is not ctypes.c_int):
                return None
            status = call(activity_ptr, signs_ptr + row * sign_stride, states_ptr + row * width,
                1, width, min(_DECODE_MAX_PANEL_ROWS, rows - row), output_ptr + row * 8)
            if status == 10:
                return None
            if status:
                raise RuntimeError("Standard CPU decode kernel reported an unknown status")
            if (call.errcheck is not None or owner._buffers.get("_packed_forward_weight") is not signs
                    or owner._buffers.get("_connection_state") is not states
                    or (signs._version, states._version) != source_versions):
                return None
        return output
    status = call(activity.data_ptr(), signs.data_ptr(), states.data_ptr(), 1, width, rows, output.data_ptr())
    if status == 10:
        return None
    if status:
        raise RuntimeError("Standard CPU decode kernel reported an unknown status")
    return output


def _direct(owner, pager, policy, *, quiet_projection=False):
    from . import model
    from .operation_auto_registry import PRIVATE_OPERATION
    from .regional_execution import _ACTIVE_REGIONAL

    if model._native_packed_projection is not model._ORDINARY_PACKED_PROJECTION:
        return False
    if quiet_projection:
        from . import jsonl_span_runtime
        if not jsonl_span_runtime.matches(model._ORDINARY_PACKED_PROJECTION,
                model._ORDINARY_PACKED_PROJECTION_ADDRESS):
            return False
        operator = model.packed_forward_i8
        stock_operator = (operator is _stock._ORIGINAL_STANDARD_I8_OPERATOR
            and jsonl_span_runtime.matches(operator, model._METAL_DECODE_DEFINITIONS[0][4]))
    elif model._native_packed_projection.__code__ is not model._ORDINARY_PACKED_PROJECTION_CODE:
        return False
    else:
        stock_operator = is_original_standard_i8_operator(model.packed_forward_i8)
    if (not stock_operator
            or _stock._library is not _STOCK_LOADER
            or owner._native_core_pager is not pager or pager.shared_resource_policy is not policy
            or current_packed_row_owner() is not owner or owner.training or PRIVATE_OPERATION.get()
            or _ACTIVE_REGIONAL.get() is not None or "_owned_staged_readout_projection" in vars(owner)
            or getattr(policy, "_cooperative_projection_auto", False)
            or getattr(policy, "_cooperative_cpu_winners", False)):
        return False
    manager = policy.device_resources
    if manager is not None:
        settings = manager.settings
        if ((settings.get("regionalExecution") or {}).get("enabled") is True
                or callable(getattr(manager, "regional_execution_provider", None))
                or any(entry.get("enabled") is True and str(entry.get("deviceId", "")).startswith("graphnpu:")
                    for entry in settings.get("allocations", ()))):
            return False
    return True


class _Workspace:
    def __init__(self, runtime, activity, owner, pager, policy, *, quiet_projection=False, extra_prefill=False):
        self.runtime, self.activity, self.owner, self.pager, self.policy = runtime, activity, owner, pager, policy
        self.tensor = self.lease = None
        self._quiet_projection = quiet_projection
        self._extra_prefill = extra_prefill

    def close(self):
        self.tensor = None
        if self.lease is not None:
            try:
                self.lease.release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self.lease = None

    def project(self, activity, signs, states, width, rows):
        if (activity is not self.activity or self.tensor is None or rows != 64
                or (width not in (512, 1024, 1536, 2048, 3072, 4096) if self._extra_prefill else width not in (2048, 4096))
                or not _quiet() or not _direct(self.owner, self.pager, self.policy, quiet_projection=self._quiet_projection)
                or type(signs) is not _TORCH[2] or states is not None and type(states) is not _TORCH[2]):
            return None
        library, call, signature = self.runtime
        if (vars(library).get("omni_standard_cpu_tiled_i8_forward") is not call
                or tuple(call.argtypes or ()) != signature or call.restype is not ctypes.c_int
                or self._extra_prefill and call.errcheck is not None):
            return None
        _check(activity, signs, states, width, rows)
        output = torch.empty((activity.shape[0], rows), dtype=torch.int64, device="cpu")
        if not _quiet() or not _direct(self.owner, self.pager, self.policy, quiet_projection=self._quiet_projection):
            return None
        status = call(activity.data_ptr(), signs.data_ptr(), None if states is None else states.data_ptr(),
            activity.shape[0], width, rows, output.data_ptr(), self.tensor.data_ptr())
        if status == 10:
            return None
        if status:
            raise RuntimeError("Standard tiled CPU projection could not restore its native thread state")
        return output


def _extra_workspace_reservation(policy):
    from . import jsonl_span_runtime
    from .offload import _optional_prefix_ladder_reserve

    ledger = policy._shared_ledger_instance
    native = getattr(ledger, "reserve", None)
    if (type(ledger) is not SharedResourceLedger or type(native) is not MethodType
            or native.__self__ is not ledger or native.__func__ is not _RAM_LEDGER_RESERVE
            or not jsonl_span_runtime.matches(_RAM_LEDGER_RESERVE, _RAM_LEDGER_RESERVE_ADDRESS)):
        return None
    # Use the original policy but never reclaim unrelated optional caches
    # just to offer these additional measured shapes a faster kernel.
    return _optional_prefix_ladder_reserve(policy, policy.reserve_ram)


def _settled_prefill_refusal(hold, error):
    """Recover an issued workspace receipt; fall back only on a proved denial."""
    from .offload import NeuralStateResourcePause, ResourcePolicy
    from .measured_cooperative_search import candidate_capacity_denied

    policy = hold.policy
    ledger = policy._shared_ledger_instance
    _, code_address = ResourcePolicy._ram_reservation_definition
    trace = error.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        values = frame.f_locals
        if id(frame.f_code) == code_address and values.get("self") is policy:
            if (values.get("operation") != _WORKSPACE_PURPOSE or values.get("estimated_bytes") != _SCRATCH
                    or values.get("_optional_coalesced") is not True):
                return False
            raw = values.get("lease")
            if type(raw) is SharedAllocationLease and raw.ledger is ledger and raw.kind == "ram":
                hold.lease = raw
                return False
            if "result" not in values and type(error) is NeuralStateResourcePause and error.__cause__ is None:
                status = values.get("status")
                return type(status) is dict and status == error.status and status.get("memoryPressure") is True
            break
        trace = trace.tb_next
    if trace is None or type(ledger) is not SharedResourceLedger:
        return False
    cause = error.__cause__
    quota = type(error) is NeuralStateResourcePause and type(cause) is SharedQuotaPause
    trace = cause.__traceback__ if quota else trace.tb_next
    while trace is not None:
        frame = trace.tb_frame
        if frame.f_code is _RAM_LEDGER_RESERVE_CODE:
            values = frame.f_locals
            raw, token = values.get("lease"), values.get("token")
            if (values.get("self") is ledger and values.get("owner") == policy.shared_resource_owner_id
                    and values.get("kind") == "ram" and values.get("byte_count") == _SCRATCH
                    and type(raw) is SharedAllocationLease and raw.ledger is ledger and raw.kind == "ram"
                    and type(token) is str and len(token) == 32 and raw.token == token):
                hold.lease = raw  # Until the exact token is proved absent.
                if quota and candidate_capacity_denied(error):
                    with ledger._transaction() as db:
                        absent = db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone() is None
                    if absent:
                        hold.lease = None
                        return True
                return False
        trace = trace.tb_next
    return False


@contextmanager
def workspace(activity, original_inputs, owner, function, *, extra_prefill=False):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        yield None
        return
    from .model import PackedAdaptiveBitLinear
    from .native_core_paging import NativeCorePager
    from .offload import NeuralStateResourcePause, ResourcePolicy
    from .measured_cooperative_search import candidate_capacity_denied

    pager = getattr(owner, "_native_core_pager", None)
    policy = getattr(pager, "shared_resource_policy", None)
    if (type(owner) is not PackedAdaptiveBitLinear or type(pager) is not NativeCorePager
            or type(policy) is not ResourcePolicy or type(activity) is not _TORCH[2]
            or type(original_inputs) is not _TORCH[2] or original_inputs.requires_grad
            or activity.dtype != torch.int8
            or (function is not _stock._ORIGINAL_STANDARD_I8_OPERATOR if extra_prefill
                else not is_original_standard_i8_operator(function))
            or not _quiet()):
        yield None
        return
    width = activity.shape[-1]
    # The outer 4096 selector retains its code audit only at B128 or above.
    # Formerly literal wide owners must not acquire per-workspace audits.
    quiet_projection = (extra_prefill or width == 2048 or (width == 4096 and type(owner.out_features) is int
        and (activity.shape[0], owner.out_features) in _GEOMETRIES_WIDE_4096))
    if not _direct(owner, pager, policy, quiet_projection=quiet_projection):
        yield None
        return
    runtime = _runtime()
    # A sidecar cannot replace a missing/unverifiable stock installation. Let
    # the original call retain its own validation order and diagnostics.
    try:
        stock = runtime is not None and _STOCK_LOADER() is not None
    except RuntimeError:
        stock = False
    if not stock or not _quiet() or not _direct(owner, pager, policy, quiet_projection=quiet_projection):
        yield None
        return
    acquire = _extra_workspace_reservation(policy) if extra_prefill else policy.reserve_ram
    if acquire is None:
        yield None
        return
    hold = _Workspace(runtime, activity, owner, pager, policy, quiet_projection=quiet_projection,
        extra_prefill=extra_prefill)
    try:
        try:
            hold.lease = acquire(_SCRATCH, _WORKSPACE_PURPOSE)
        except BaseException as error:
            if extra_prefill:
                try:
                    denied = _settled_prefill_refusal(hold, error)
                except BaseException as proof:
                    error.workspace_admission_proof_error = proof
                    denied = False
                if not denied:
                    raise
            elif not isinstance(error, (NeuralStateResourcePause, MemoryError)) or not candidate_capacity_denied(error):
                raise
        if hold.lease is not None and _quiet() and _direct(owner, pager, policy, quiet_projection=quiet_projection):
            try:
                hold.tensor = torch.empty(_SCRATCH // 4, dtype=torch.float32, device="cpu")
            except MemoryError:
                hold.close()
        yield hold if hold.tensor is not None else None
    except BaseException as error:
        try:
            hold.close()
        except BaseException as cleanup:
            error.cleanup_error, error.retirement_owner = cleanup, hold
        raise
    else:
        hold.close()


_CODES = callback_code_tree((_quiet.__code__, _direct.__code__, workspace.__wrapped__.__code__,
    _extra_workspace_reservation.__code__, _settled_prefill_refusal.__code__, _Workspace.project.__code__,
    decode_i8_into.__code__, grouped_decode_i8.__code__, _stock_grouped_decode_dispatch.__code__))
