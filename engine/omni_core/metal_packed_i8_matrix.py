"""Exact integer SIMD-group matrix primitive over existing packed streams.

The caller owns output/operand RCC admission. Only fixed 4352/11264-byte threadgroup
tiles are decoded, not an expanded learned matrix or floating master. FP32 is
an exact compute representation for these bounded integer sums, never a model
precision change. Import/availability checks perform no neural work.
"""
from __future__ import annotations

from functools import lru_cache
from contextlib import contextmanager
from pathlib import Path
from collections import OrderedDict
import ctypes
import hashlib
import threading
import time

import torch

MATRIX_SHADER_SHA256 = "34d16e9c221db59e1fcc90c582a55e3c5ab8b8f249698051e21490367366091d"
MATRIX_SHARED_BYTES = {8: 4352, 32: 11264}
_PREFERENCES = OrderedDict()
_PREFERENCE_LOCK = threading.Lock()
_CALIBRATING = False
_PROFILE_LIFETIME_NS = 300_000_000_000
_CALIBRATION_BUDGET_NS = 250_000_000
_MAX_CALIBRATION_PRODUCTS = 1 << 30
_MAX_CALIBRATION_READBACK_BYTES = 65536


@lru_cache(maxsize=1)
def _threadgroup_memory_limit():
    """Conservative limit over actual Metal devices; release retained array."""
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal.MTLCopyAllDevices.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        send_size = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        send_item = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        send_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        devices = metal.MTLCopyAllDevices()
        if not devices: return 0
        try:
            count = send_size(devices, objc.sel_registerName(b"count"))
            limit = None
            for index in range(count):
                device = send_item(devices, objc.sel_registerName(b"objectAtIndex:"), index)
                size = send_size(device, objc.sel_registerName(b"maxThreadgroupMemoryLength"))
                limit = size if limit is None else min(limit, size)
            return 0 if limit is None else limit
        finally:
            # MTLCopyAllDevices is NS_RETURNS_RETAINED (Metal/MTLDevice.h).
            send_void(devices, objc.sel_registerName(b"release"))
    except (OSError, AttributeError):
        return 0


@lru_cache(maxsize=1)
def matrix_library():
    if not torch.backends.mps.is_available() or not callable(getattr(torch.mps, "compile_shader", None)):
        return None
    try:
        source = Path(__file__).with_name("kernels").joinpath("packed_i8_matrix.metal").read_text()
    except FileNotFoundError:
        return None
    if hashlib.sha256(source.encode()).hexdigest() != MATRIX_SHADER_SHA256:
        raise RuntimeError("packed integer matrix shader source integrity mismatch")
    try:
        return torch.mps.compile_shader(source)
    except (RuntimeError, SyntaxError) as error:
        message = str(error).lower()
        if "simdgroup" in message and any(reason in message for reason in
                ("not available", "unavailable", "not supported", "unsupported", "requires apple", "only supported on", "requires metal")):
            return None
        raise  # Do not hide a corrupt shader, compilation bug or real OOM.


def _kernel(block_samples):
    library = matrix_library()
    if library is None: return None
    kernel = library.omni_packed_i8_matrix32 if block_samples == 32 else library.omni_packed_i8_matrix
    threads = 128 if block_samples == 32 else 32
    if (kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < threads
            or kernel.static_thread_group_memory_length > _threadgroup_memory_limit()
            or MATRIX_SHARED_BYTES[block_samples] > _threadgroup_memory_limit()):
        return None
    return kernel


def dispatch_matrix_i8(output, activity, signs, strengths, width, rows, *, codec="standard16", block_samples=None):
    """Private checked primitive; returns no replacement tensor or authority."""
    if (codec not in {"standard16", "ultra26"} or type(width) is not int or type(rows) is not int
            or min(width, rows) < 0 or activity.ndim != 2 or activity.shape[1] != width
            or activity.dtype != torch.int8 or output.dtype != torch.int64
            or tuple(output.shape) != (activity.shape[0], rows) or signs.dtype != torch.uint8
            or tuple(signs.shape) != (rows, (width + 3) // 4)
            or activity.device.type != "mps"):
        raise ValueError("matrix primitive changed the packed i8 geometry")
    tensors = [output, activity, signs]
    if strengths is not None:
        expected = (rows, width) if codec == "standard16" else (rows, (width * 5 + 7) // 8)
        if strengths.dtype != torch.uint8 or tuple(strengths.shape) != expected:
            raise ValueError("matrix primitive changed the packed strength geometry")
        tensors.append(strengths)
    elif codec == "ultra26":
        raise ValueError("Ultra matrix execution requires its strength stream")
    if any(value.device != activity.device or not value.is_contiguous() for value in tensors):
        raise ValueError("matrix primitive needs existing contiguous same-device operands")
    if output.numel() and any(value.untyped_storage().data_ptr() == output.untyped_storage().data_ptr() for value in tensors[1:]):
        raise ValueError("matrix output cannot alias a packed input or activity")
    if max(activity.numel(), signs.numel(), rows * width, output.numel(), width * 5) > 0xffffffff:
        raise NotImplementedError("matrix primitive requires bounded 32-bit indexing tiles")
    if block_samples is None: block_samples = 32 if activity.shape[0] >= 32 and width >= 256 else 8
    if block_samples not in MATRIX_SHARED_BYTES: raise ValueError("matrix primitive has an unknown sample tile")
    kernel = _kernel(block_samples)
    if kernel is None: raise NotImplementedError("Metal SIMD-group matrix execution is unavailable")
    if output.numel():
        group_threads = 128 if block_samples == 32 else 32
        kernel(output, activity, signs, signs if strengths is None else strengths,
            width, rows, activity.shape[0], int(codec == "ultra26"), int(strengths is not None),
            threads=(((rows + 7) // 8) * group_threads, (activity.shape[0] + block_samples - 1) // block_samples, 1),
            group_size=(group_threads, 1, 1))
    return output


def _tensor_frontier(value):
    if value is None: return None
    try: version = int(value._version)
    except RuntimeError:
        raise NotImplementedError("unversioned inference activity cannot certify calibration custody") from None
    return (id(value), version, str(value.device), str(value.dtype), tuple(value.shape), tuple(value.stride()),
        int(value.storage_offset()), int(value.untyped_storage().data_ptr()))


def _safe_to_calibrate():
    if not callable(getattr(torch.mps, "recommended_max_memory", None)):
        return False  # Older supported Torch workers keep the ordinary path.
    from .reply_execution_planner import inference_thread_stopped
    if inference_thread_stopped(): return False
    maximum = torch.mps.recommended_max_memory()
    return maximum > 0 and torch.mps.driver_allocated_memory() * 10 < maximum * 9


def _require_calibrated_output_delivery(unchanged, output, final_frontier):
    # The actual proof grant's retirement runs after the final byte comparison.
    # Stop or a changed source/output here cannot publish that older result.
    from .reply_execution_planner import inference_thread_stopped
    if inference_thread_stopped():
        raise InterruptedError("Metal calibration stopped before output delivery")
    if not unchanged() or _tensor_frontier(output) != final_frontier:
        raise RuntimeError("Metal calibration source or output changed before delivery")


@contextmanager
def _calibration_output_check(output, reserve):
    """Verify one actual trial with bounded, owner-admitted CPU byte buffers."""
    if not callable(reserve):
        yield None
        return
    if (type(output) is not torch.Tensor or output.device.type != "mps" or output.ndim != 2
            or output.dtype not in (torch.int64, torch.float32) or not output.is_contiguous()
            or output.is_neg() or output.is_conj()):
        yield None
        return
    size = output.numel() * output.element_size()
    if not 0 < size <= _MAX_CALIBRATION_READBACK_BYTES:
        yield None
        return
    from .generation_history import GenerationHistoryCustodyError, _HistoryPromise
    from .offload import NeuralStateResourcePause
    from .ultra_temporal import UltraTemporalPause
    promise = _HistoryPromise(None)
    try:
        promise.lease = reserve(2 * size + 65536, "Metal calibration exact-output host buffers")
    except (NeuralStateResourcePause, UltraTemporalPause) as error:
        if getattr(error, "retirement_owner", None) is not None: raise
        yield None
        return
    if promise.lease is None:
        yield None
        return

    raw = expected = probe = None
    captured, operation_error = False, None
    try:
        def verify(is_ordinary):
            nonlocal captured
            if not captured and not is_ordinary: return None
            try:
                if not captured:
                    expected.copy_(raw, non_blocking=False)
                    captured = True
                    return True
                probe.copy_(raw, non_blocking=False)
                return torch.equal(expected, probe)
            except (NeuralStateResourcePause, UltraTemporalPause) as error:
                if getattr(error, "retirement_owner", None) is not None: raise
                return None

        try:
            raw = output.view(torch.uint8)
            expected = torch.empty(tuple(raw.shape), dtype=torch.uint8, device="cpu")
            promise.bind(expected)
            probe = torch.empty(tuple(raw.shape), dtype=torch.uint8, device="cpu")
            promise.bind(probe)
        except (NeuralStateResourcePause, UltraTemporalPause, MemoryError, torch.OutOfMemoryError) as error:
            if getattr(error, "retirement_owner", None) is not None: raise
            verify = None
        yield verify
    except BaseException as error:
        operation_error = error
        raise
    finally:
        raw = expected = probe = None
        try:
            promise.close()
        except GenerationHistoryCustodyError as cleanup:
            if operation_error is None: raise
            try:
                operation_error.metal_calibration_retirement_owner = promise
                operation_error.metal_calibration_cleanup_error = cleanup.operation_error
            except BaseException:
                pass  # The existing history retry pass still owns the grant.


def _standard_calibration_reserve():
    from .packed_collective_hooks import current_packed_row_owner
    owner = current_packed_row_owner()
    pager = getattr(owner, "_native_core_pager", None)
    return getattr(getattr(pager, "shared_resource_policy", None), "reserve_ram", None)


def _calibrate_variant(ordinary, alternative, unchanged, allowed, *, clock=time.perf_counter_ns,
                       synchronize=torch.mps.synchronize, budget_ns=_CALIBRATION_BUDGET_NS,
                       verify_output=None):
    return _calibrate_variants(ordinary, ((True, alternative),), unchanged, allowed,
        clock=clock, synchronize=synchronize, budget_ns=budget_ns, verify_output=verify_output)


def _calibrate_variants(ordinary, alternatives, unchanged, allowed, *, clock=time.perf_counter_ns,
                        synchronize=torch.mps.synchronize, budget_ns=_CALIBRATION_BUDGET_NS,
                        verify_output=None):
    """Pure-kernel controls only; returns (preferred_variant, output_ready).

    A None preference means the trial never finished with valid evidence,
    not that the alternatives lost a completed comparison.
    One already-admitted device output is overwritten. The optional byte
    verifier runs outside each kernel's measured interval, but counts against
    the calibration deadline. No sampled result, model callback, learning,
    parameter update or random draw occurs.
    The elapsed budget is checked at safe kernel boundaries, not an unsafe
    interruption of a GPU command already running.
    """
    started, ready, last_ordinary = clock(), False, False
    baseline = []
    candidates = {key: [] for key, _ in alternatives}

    def admissible(): return clock() - started < budget_ns and unchanged() and allowed()
    def run(function, is_ordinary):
        nonlocal ready, last_ordinary
        synchronize()
        begin = clock()
        function()  # Actual failures are never converted into a preference.
        synchronize()
        elapsed = clock() - begin
        ready, last_ordinary = True, is_ordinary
        return elapsed
    def fallback():
        if ready and not last_ordinary: run(ordinary, True)
        return None, ready
    def exact():
        return verify_output is None or (admissible() and verify_output(last_ordinary) is True and admissible())

    if not admissible(): return None, False
    run(ordinary, True)
    if not exact(): return fallback()
    for _, alternative in alternatives:
        if not admissible(): return fallback()
        run(alternative, False)  # Excluded lazy kernel/page warmup.
        if not exact(): return fallback()
    for round_index in range(2):
        if not admissible(): return fallback()
        before = run(ordinary, True)
        if not exact(): return fallback()
        for key, alternative in (alternatives if round_index == 0 else reversed(alternatives)):
            if not admissible(): return fallback()
            candidates[key].append(run(alternative, False))
            if not exact(): return fallback()
        if not admissible(): return fallback()
        after = run(ordinary, True)
        if not unchanged() or not allowed(): return fallback()
        if not exact(): return fallback()
        baseline.extend((before, after))
    # The final synchronized command itself can use the remaining budget.
    if clock() - started >= budget_ns: return None, True
    minimum, maximum = min(baseline), max(baseline)
    if minimum <= 0 or any(min(times) <= 0 for times in candidates.values()): return None, True
    margin = max(300, ((maximum - minimum) * 20000 + minimum - 1) // minimum)
    eligible = [key for key, times in candidates.items() if max(times) * 10000 < minimum * (10000 - margin)]
    return min(eligible, key=lambda key: max(candidates[key]), default=False), True


def maybe_dispatch_matrix_i8(output, activity, signs, strengths, width, rows, *, ordinary,
                             ordinary_identity, ordinary_source_sha=None, codec="standard16"):
    """Same-owner primitive variant choice, never backend/route authority."""
    global _CALIBRATING
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return False
    if type(ordinary_identity) is not int or ordinary_identity < 0:
        raise ValueError("matrix variant cache needs a scalar native-library identity")
    if (type(ordinary_source_sha) is not str or len(ordinary_source_sha) != 64
            or any(value not in "0123456789abcdef" for value in ordinary_source_sha)):
        return False
    samples = activity.shape[0]
    if (activity.device.type != "mps" or samples < 8 or rows < 8 or width < 32
            or width > 65536 or samples * rows * width > _MAX_CALIBRATION_PRODUCTS):
        return False
    key = (str(activity.device), str(torch.__version__), MATRIX_SHADER_SHA256, ordinary_source_sha, ordinary_identity,
        samples, width, rows, codec, strengths is not None)
    now = time.perf_counter_ns()
    with _PREFERENCE_LOCK:
        entry = _PREFERENCES.pop(key, None)
        if entry is not None and now < entry[1]:
            _PREFERENCES[key] = entry
            preferred = entry[0]
        elif _CALIBRATING:
            return False
        else:
            preferred = None
            _CALIBRATING = True
    if preferred is False: return False
    if preferred is not None:
        dispatch_matrix_i8(output, activity, signs, strengths, width, rows, codec=codec, block_samples=preferred)
        return True
    try:
        if not _safe_to_calibrate(): return False
        reserve = _standard_calibration_reserve()
        if not callable(reserve): return False
        try:
            before = tuple(_tensor_frontier(value) for value in (activity, signs, strengths))
            # Match the output proof's closed type; do not ask a custom
            # tensor for metadata that the verifier would never inspect.
            if type(output) is not torch.Tensor: return False
            _tensor_frontier(output)  # Versionless output cannot prove final delivery.
        except NotImplementedError: return False
        # TensorFold's shape tuning times every capable tile on the same
        # product; the larger workgroup is not automatically the winner.
        candidates = (8, 32) if samples >= 32 and width >= 256 else (8,)
        candidates = tuple(block for block in candidates if _kernel(block) is not None)
        if not candidates: return False
        def unchanged(): return before == tuple(_tensor_frontier(value) for value in (activity, signs, strengths))
        def dispatch(block_samples):
            return lambda: dispatch_matrix_i8(output, activity, signs, strengths, width, rows,
                codec=codec, block_samples=block_samples)
        remaining = _CALIBRATION_BUDGET_NS - (time.perf_counter_ns() - now)
        if remaining <= 0: return False
        with _calibration_output_check(output, reserve) as verify_output:
            if verify_output is None: return False
            remaining = _CALIBRATION_BUDGET_NS - (time.perf_counter_ns() - now)
            if remaining <= 0: return False
            if len(candidates) == 1:
                winner, ready = _calibrate_variant(ordinary, dispatch(candidates[0]), unchanged, _safe_to_calibrate,
                    budget_ns=remaining, verify_output=verify_output)
                if winner is True: winner = candidates[0]
            else:
                winner, ready = _calibrate_variants(ordinary, tuple((block, dispatch(block)) for block in candidates),
                    unchanged, _safe_to_calibrate, budget_ns=remaining, verify_output=verify_output)
            final_frontier = _tensor_frontier(output) if ready else None
        if ready:
            decided_at = (time.perf_counter_ns()
                if winner is not None and _safe_to_calibrate() else None)
            _require_calibrated_output_delivery(unchanged, output, final_frontier)
        if ready and decided_at is not None:
            if decided_at - now < _CALIBRATION_BUDGET_NS:
                with _PREFERENCE_LOCK:
                    _PREFERENCES[key] = (winner, decided_at + _PROFILE_LIFETIME_NS)
                    while len(_PREFERENCES) > 64: _PREFERENCES.popitem(last=False)
        return ready
    finally:
        with _PREFERENCE_LOCK: _CALIBRATING = False


_ORIGINAL_MATRIX_SELECTOR = maybe_dispatch_matrix_i8
_ORIGINAL_MATRIX_SELECTOR_CODE = maybe_dispatch_matrix_i8.__code__
_ORIGINAL_MATRIX_SELECTOR_ID = id(_ORIGINAL_MATRIX_SELECTOR_CODE)


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
