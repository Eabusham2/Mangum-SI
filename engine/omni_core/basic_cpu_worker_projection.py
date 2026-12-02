"""Basic CPU-only weight candidates for the existing measured selector.

The source remains on its issuer thread. The companion borrows immutable
packed bytes and joins its private pthreads before returning. It never owns
bias, inspection, learning, or a saved model/cache result.
"""
from __future__ import annotations

import ctypes
from math import gcd
from pathlib import Path
import sys
from typing import NamedTuple

import torch

from .basic_cpu_worker_kernel import (FORWARD_EXPORT, STOCK_SOURCE, WORKER_LIBRARY, WORKER_MANIFEST,
    WORKER_SOURCE, WORKERS_UNAVAILABLE, cpu_worker_runtime_supported, load_basic_cpu_worker_kernel)
from .basic_kernel_bindings import capture_basic_kernel_bindings, require_basic_kernel_bindings
from .basic_native_kernel import BASIC_SCRATCH_BYTES, require_basic_kernel_success
from .execution_instrumentation import callback_code_tree, python_callbacks_clear
from .measured_cooperative_search import CandidateUnavailable, LiveCpuUnavailable, _CandidateSlow, candidate_capacity_denied
from .trusted_backend_extensions import ordinary_native_observers_qualified


# C++ uses a fresh 1 MiB stack + a 16 KiB guard, not Python's stack default.
# Allow another rounded MiB for each worker's other process allocations.
_STACK_PER_EXTRA = 2 * 1024 * 1024
_MIN_WORK = 8 * 1024 * 1024  # An optional-tuning crossover, never a work limit.
_STACK_LABEL = "Basic CPU native companion owned pthread stacks"
_TRIAL_LABEL = "Basic CPU worker qualification outputs"
_MAPPING_LABEL = "Basic CPU worker verified native mapping"
_TUNE_LAYOUT = 2
_ABSENT = object()


class _StockPath(LiveCpuUnavailable):
    """Comparison declined without ever writing the current public output."""


class _Fenv(ctypes.Structure):
    # Darwin arm64 SDK fenv_t: FPSR followed by FPCR, both uint64.
    _fields_ = [("status", ctypes.c_uint64), ("control", ctypes.c_uint64)]


class _WeightResult(NamedTuple):
    output: torch.Tensor
    scratch: torch.Tensor
    status_flags: int | None
    workers: int


def _stamp(path):
    value = path.lstat()
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _quiet(source):
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from .basic_learning import _OPERATIONAL_READS
    from .basic_packed_owner import _Fence, _ReadOnlyOriginals

    fences = (source._fence,) if source._extra_fence is None else (source._fence, source._extra_fence)
    actual = _get_current_dispatch_mode_stack()
    return (source._learning_step is None and source not in _OPERATIONAL_READS
        and ordinary_native_observers_qualified() and len(actual) == len(fences)
        and all(type(fence) is _Fence and fence.active and type(mode) is _ReadOnlyOriginals and mode is fence.mode
            for fence, mode in zip(fences, actual))
        and not torch.overrides._get_current_function_mode_stack()
        and _CALLBACK_CODES is not None
        and python_callbacks_clear((*_CALLBACK_CODES, type(source)._compute.__code__,
            _ReadOnlyOriginals.__torch_dispatch__.__code__)))


def _eligible(source, activity):
    layout, batch = source._owner.layout, source._geometry[1]
    if (source._operation != "forward" or batch * layout.columns * layout.rows < _MIN_WORK
            or layout.columns > (1 << 20) or sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 11, 9) or torch.__version__ != "2.10.0"
            or not cpu_worker_runtime_supported()
            or type(activity) is not torch.Tensor or activity.device.type != "cpu"
            or activity.dtype != torch.float32 or not activity.is_contiguous()):
        return None
    if not _quiet(source):
        return None
    axis = "rows" if batch == 1 else "samples"
    quantum = 1024 // gcd(layout.columns, 1024) if batch == 1 else 4
    extent = layout.rows if batch == 1 else batch
    tiles = (1 + (extent - 1) // quantum) if batch == 1 else batch // quantum
    try:
        import psutil
        physical, allowance = psutil.cpu_count(logical=False), torch.get_num_threads()
    except InterruptedError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    if type(physical) is not int or type(allowance) is not int:
        return None
    counts = tuple(count for count in (2, 4) if count <= min(tiles, physical, allowance))
    return (axis, extent, quantum, tiles, physical, allowance, counts) if counts else None


def _variants(plan, axis, geometry):
    name, extent, quantum, tiles, _physical, _allowance, choices = geometry
    if axis != name or plan != (("cpu", 0, extent),):
        return ()
    return tuple((tuple(("cpu", quantum * (tiles * part // count), extent if part + 1 == count
        else quantum * (tiles * (part + 1) // count)) for part in range(count)), axis) for count in choices)


class _CpuImage:
    def __init__(self, pair, tracked):
        image, original = pair
        self.targets = capture_basic_kernel_bindings(image, (FORWARD_EXPORT,))
        if require_basic_kernel_bindings(self.targets)[0] is not original:
            raise RuntimeError("Basic CPU worker loader lost its verified export")
        self.files = tracked
        # The two platform functions are only used to isolate a private
        # calibration C call, never to restore over a resource/Stop callback.
        process = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        for name in ("fegetenv", "fesetenv"):
            call = getattr(process, name)
            call.argtypes, call.restype = [ctypes.c_void_p], ctypes.c_int
        self.env = capture_basic_kernel_bindings(process, ("fegetenv", "fesetenv"))

    def require(self):
        if any(_stamp(path) != expected for path, expected in self.files):
            raise RuntimeError("Basic CPU worker artifact/source changed after verification")
        return require_basic_kernel_bindings(self.targets)[0]

    def current_fenv(self):
        get, set_env = require_basic_kernel_bindings(self.env)
        value = _Fenv()
        if get(ctypes.byref(value)) != 0:
            raise RuntimeError("Basic CPU worker cannot read its floating environment")
        return get, set_env, value


def _call_private(image, function, operands, workers):
    get, put, original = image.current_fenv()
    if original.control != 0:
        raise _StockPath
    clean, after = _Fenv(0, 0), _Fenv()
    if put(ctypes.byref(clean)) != 0:
        raise RuntimeError("Basic CPU comparison could not isolate its floating environment")
    try:
        status = function(*operands, workers) if workers > 1 else function(*operands)
        if get(ctypes.byref(after)) != 0 or after.control != 0:
            raise RuntimeError("Basic CPU comparison changed its floating control")
    finally:
        if put(ctypes.byref(original)) != 0:
            raise RuntimeError("Basic CPU comparison could not restore caller floating flags")
    return status, int(after.status)


def _matches_live(left, right):
    return (torch.equal(left.output.view(torch.int32), right.output.view(torch.int32))
        and torch.equal(left.scratch, right.scratch))


def _matches(left, right):
    return left.status_flags == right.status_flags and _matches_live(left, right)


def _check(cancelled):
    if cancelled():
        raise InterruptedError("Basic measured projection cancelled")


def _image(controller, source, working_set, cancelled):
    image = controller.cpu_worker_image
    if image is _ABSENT:
        return None
    if image is not None:
        return image
    root = source._owner._kernel_directory
    directory = (Path(__file__).with_name("native") if root is None else Path(root)).absolute()
    library, manifest = directory / WORKER_LIBRARY, directory / WORKER_MANIFEST
    if not library.exists() and not manifest.exists() and not library.is_symlink() and not manifest.is_symlink():
        controller.cpu_worker_image = _ABSENT
        return None
    source_root = Path(__file__).with_name("kernels")
    tracked = tuple((path, _stamp(path)) for path in (library, manifest, source_root / WORKER_SOURCE, source_root / STOCK_SOURCE))
    window = working_set(controller, 65536 + 2 * tracked[0][1][3], _MAPPING_LABEL, metadata=True)
    try:
        window.admit()
    except (RuntimeError, MemoryError) as error:
        if not window.closed or not candidate_capacity_denied(error):
            raise
        _check(cancelled)
        source.require()
        return None
    try:
        _check(cancelled)
        source.require()
        value = _CpuImage(load_basic_cpu_worker_kernel(directory), tracked)
        value.require()
        _check(cancelled)
        source.require()
    except BaseException as error:
        _release_preserving_stop(window, error)
        if isinstance(error, InterruptedError):
            error.basic_cpu_worker_source = source
        raise
    controller.cpu_worker_image = value
    return value


def _release_preserving_stop(window, operation_error):
    try:
        window.release()
    except BaseException as cleanup:
        if not isinstance(operation_error, InterruptedError) or isinstance(operation_error, _CandidateSlow):
            raise
        operation_error.basic_cpu_worker_cleanup_error = cleanup
        operation_error.basic_cpu_worker_retirement_owner = window.controller
        raise operation_error from cleanup


def try_basic_cpu_weight(controller, source, activity, output, cpu_targets, binding, cancelled, working_set, *, warm_binding=None):
    geometry = _eligible(source, activity)
    if geometry is None:
        return False
    if warm_binding is not None:
        image = controller.cpu_worker_image
        if type(image) is not _CpuImage:
            return False  # Best Work does not load a new companion or map its source.
    else:
        image = _image(controller, source, working_set, cancelled)
    if image is None or image.current_fenv()[2].control != 0:
        return False
    from .basic_packed_owner import _BasicOutputStorage, _tensor_binding

    owner, (library, targets) = source._owner, cpu_targets
    layout = owner.layout
    batch = source._geometry[1]
    stock = targets[1]
    buffers = dict(owner._canonical())
    input_args = (activity.data_ptr(), activity.numel(), buffers["_basic_codes"].data_ptr(),
        layout.weights.code_bytes, buffers["_basic_scales_le"].data_ptr(),
        layout.weights.scale_bytes, batch, layout.columns, layout.rows)
    output_receipt = _tensor_binding(output)
    key = ("basic-cpu-native-weights", batch, layout.columns, layout.rows, layout.bias)
    epoch = owner.mutation_epoch
    tuning_binding = (binding, _TUNE_LAYOUT, image.files, geometry, id(stock), epoch)
    # Same actual owner/home ABI/physical worker allowance/learned epoch;
    # the prefill and decode shapes keep separate exact SIMD geometries.
    joint_binding = (binding, _TUNE_LAYOUT, image.files, geometry[4:6], id(stock), epoch)
    trial_owner = None

    def source_current():
        # A changed control/identity is a hard refusal, not permission to
        # replay a partially published operation or use an old timing hint.
        return (controller.active_source is source and owner.mutation_epoch == epoch
            and (controller.identity()[0] if warm_binding is None else warm_binding()) == binding
            and _tensor_binding(output) == output_receipt
            and torch.get_num_threads() == geometry[5])

    def begin_qualification():
        nonlocal trial_owner
        holder = _BasicOutputStorage(owner)
        # Reference, preceding control and current result can coexist. The
        # fourth quantum covers comparison/view and handoff overlap. Exact
        # storage witnesses retain this grant even on a surviving traceback.
        try:
            window = working_set(controller, 65536 + 4 * (output.numel() * 4 + BASIC_SCRATCH_BYTES), _TRIAL_LABEL)
            try:
                window.admit()
            except (RuntimeError, MemoryError) as error:
                if not window.closed or not candidate_capacity_denied(error):
                    raise
            if window.closed:
                _check(cancelled)
                source.require()
                raise CandidateUnavailable("Basic CPU worker comparisons do not fit the original RCC")
            holder.lease, window.lease = window.lease, None
            window.release()
            trial_owner = holder
        except BaseException:
            holder.close()
            raise

    def invoke(out, scratch, count, stop, *, private):
        if not _quiet(source):
            raise _StockPath
        _check(stop)
        output_binding = _tensor_binding(out), _tensor_binding(scratch)
        window = None
        if count > 1:
            window = working_set(controller, _STACK_PER_EXTRA * (count - 1), _STACK_LABEL)
            try:
                window.admit()
            except (RuntimeError, MemoryError) as error:
                if not window.closed or not candidate_capacity_denied(error):
                    raise
            if window.closed:
                # Leave the original capacity exception's frame first. A
                # clean decline must not hold its trial buffers through an
                # unnecessary chained traceback on a pressured device.
                _check(stop)
                source.require()
                raise LiveCpuUnavailable("Basic CPU worker stacks do not fit the original RCC")
        operation_error = None
        try:
            _check(stop)
            source.require()
            function = image.require() if count > 1 else stock
            if owner._kernel_targets(library)[1] is not stock or not source_current():
                raise RuntimeError("Basic CPU worker lost its original ABI3 source/binding")
            if not _quiet(source):
                raise _StockPath
            if (_tensor_binding(out), _tensor_binding(scratch)) != output_binding:
                raise RuntimeError("Basic CPU worker lost its exact admitted output/scratch")
            operands = (*input_args, out.data_ptr(), out.numel(), scratch.data_ptr(), BASIC_SCRATCH_BYTES)
            if private:
                status, flags = _call_private(image, function, operands, count)
            else:
                flags = None
                status = function(*operands, count) if count > 1 else function(*operands)
            if count > 1 and status == WORKERS_UNAVAILABLE:
                raise LiveCpuUnavailable("Basic CPU worker declined before writing original buffers")
            if count > 1 and status == 9:
                # This companion status can mean the C caller no longer
                # has proof of actual pthread stack/handle retirement.
                window.unknown = True
            if private and status != 0 and count == 1:
                # Let the genuine incumbent own its original diagnostic,
                # output/scratch and floating effects when called once.
                raise _StockPath
            require_basic_kernel_success(status)
            _check(stop)
        except BaseException as error:
            operation_error = error
            raise
        finally:
            if window is not None:
                try:
                    _release_preserving_stop(window, operation_error)
                finally:
                    operation_error = None
        _check(stop)
        source.require()
        if (_tensor_binding(out), _tensor_binding(scratch)) != output_binding:
            raise RuntimeError("Basic CPU worker changed its admitted output/scratch binding")
        return _WeightResult(out, scratch, flags, count)

    def run_live(plan, _axis, stop):
        return invoke(output, source._scratch, len(plan), stop, private=False)

    def run_trial(plan, _axis, stop):
        if trial_owner is None:
            raise RuntimeError("Basic CPU worker comparison has no original output grant")
        scratch = torch.empty_like(source._scratch)
        trial_owner.bind(scratch)
        scratch.copy_(source._scratch)
        private_output = torch.empty_like(output)
        trial_owner.bind(private_output)
        return invoke(private_output, scratch, len(plan), stop, private=True)

    try:
        axis, extent = geometry[:2]
        plans = _variants((("cpu", 0, extent),), axis, geometry)
        result = controller.search.execute_cpu_sliced(key=key, binding=tuning_binding, axis=axis, extent=extent,
            variants=plans, run_live=run_live, run_trial=run_trial, matches=_matches, matches_live=_matches_live,
            cancelled=cancelled, validate=source_current, begin_qualification=begin_qualification,
            joint_binding=joint_binding, **({"reuse_only": True} if warm_binding is not None else {}))
        if warm_binding is not None:
            return result is not None
        controller.last = {**controller.search.status(key), "timingScope": "basic-cpu-weight-projection",
            "cpuWeightWorkers": result.workers}
        return True
    except _StockPath:
        if warm_binding is None and key in controller.search.states:
            controller.search._retire(key)
        _check(cancelled)
        source.require()
        return False
    except InterruptedError as error:
        error.basic_cpu_worker_source = source
        raise
    finally:
        if trial_owner is not None:
            trial_owner.close()


_CALLBACK_CODES = callback_code_tree(tuple(function.__code__ for function in (
    _eligible, _quiet, _call_private, _matches, _matches_live, try_basic_cpu_weight,
    _CpuImage.require, _CpuImage.current_fenv, _image, _release_preserving_stop)))
