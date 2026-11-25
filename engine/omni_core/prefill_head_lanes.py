"""Optional head and query-position lanes for one already-read CPU prefill tile."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import platform
import sys
import threading
from time import perf_counter_ns

import torch
from torch.overrides import _get_current_function_mode
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .execution_instrumentation import callback_code_tree, python_callbacks_clear
from .measured_cooperative_search import candidate_capacity_denied
from .offload import ResourcePolicy


_STOCK_MATMUL, _STOCK_TENSOR = torch.matmul, torch.Tensor
_STOCK_CAT, _STOCK_EQUAL = torch.cat, torch.equal
_WORKER_RAM = 8 * 1024 * 1024
_COST = OrderedDict()
_QUERY_COST = OrderedDict()
_COST_LOCK = threading.Lock()
_POLICY = ResourcePolicy
_RESERVE = ResourcePolicy.reserve_ram
_STOCK_MAXIMUM = torch.maximum
_STAT_OPERATORS = tuple((name, getattr(_STOCK_TENSOR, name)) for name in
    ("__getitem__", "__sub__", "__mul__", "__add__", "amax", "sum", "exp", "contiguous", "view"))


@lru_cache(maxsize=1)
def _reference_backend():
    # ATen 2.10 arm64 without MKL/ACL computes independent CPU GEMMs
    # over batch members. Slicing heads cannot regroup any dot product.
    return (sys.platform == "darwin" and platform.machine() == "arm64"
        and torch.__version__ == "2.10.0" and not torch.backends.mkl.is_available()
        and not torch.backends.mkldnn.is_available())


def _quiet():
    return (torch.matmul is _STOCK_MATMUL and torch.Tensor is _STOCK_TENSOR
        and torch.cat is _STOCK_CAT and torch.equal is _STOCK_EQUAL
        and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
        and torch.get_float32_matmul_precision() == "highest" and torch.get_num_threads() == 1
        and _get_current_dispatch_mode() is None and _get_current_function_mode() is None
        and python_callbacks_clear(_LANE_CODES, include_future_threads=True))


def _lane(query, keys, inference):
    with torch.inference_mode(inference), torch.no_grad():
        return _STOCK_MATMUL(query, keys)


def _split_score(query, keys):
    # TensorFold csa2_attn.metal stages independent prompt head lanes after
    # the inputs are resident. Borrow those lanes, not its different softmax.
    # Join both lanes before returning or releasing their prepaid stack.
    half = query.shape[1] // 2
    left = query[:, :half], keys[:, :half]
    right = query[:, half:], keys[:, half:]
    inference = torch.is_inference_mode_enabled()
    own = other = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="omni-prefill-head") as pool:
        try:
            other = pool.submit(_lane, *right, inference)
            own = _STOCK_MATMUL(*left)
            return _STOCK_CAT((own, other.result()), dim=1)
        finally:
            own = other = None  # The executor still joins before its outer lease retires.


def maybe_resident_prefill_score(query, keys, policy):
    """Split only heads of QK, leaving the caller's mask/reducer/Stop untouched."""
    if (type(query) is not _STOCK_TENSOR or type(keys) is not _STOCK_TENSOR
            or query.requires_grad or keys.requires_grad or query.dtype != torch.float32 or keys.dtype != torch.float32
            or query.device.type != "cpu" or keys.device != query.device
            or query.shape[0] != 1 or query.shape[1] not in (8, 16, 32)
            or not 64 <= query.shape[2] <= 256 or not 64 <= keys.shape[3] <= 256
            or query.shape[3] not in (64, 128, 256) or query.stride(-1) != 1 or keys.stride(-2) != 1
            or type(policy) is not _POLICY or type(policy).reserve_ram is not _RESERVE
            or "reserve_ram" in vars(policy) or not _reference_backend() or not _quiet()):
        return None
    key = (query.shape, keys.shape, query.stride(), keys.stride(), torch.is_inference_mode_enabled())
    with _COST_LOCK: chosen = _COST.get(key)
    if chosen is False: return None
    # A full score tile is already admitted by the owner. This optional
    # request covers the additional lane results, join, trial and stack.
    amount = _WORKER_RAM + 65536 + 3 * query.shape[1] * query.shape[2] * keys.shape[3] * 4
    before = after = candidate = None
    if chosen is None:
        start = perf_counter_ns()
        before = _STOCK_MATMUL(query, keys)
        first = perf_counter_ns() - start
    start = perf_counter_ns()
    entered = False
    try:
        with policy.reserve_ram(amount, "resident prefill head-lane staging", _optional_coalesced=True):
            entered = True
            if not _quiet(): return before
            if chosen is True: return _split_score(query, keys)
            try:
                candidate = _split_score(query, keys)
                measured = perf_counter_ns()
                after = _STOCK_MATMUL(query, keys)
                elapsed, stock = measured - start, min(first, perf_counter_ns() - measured)
                exact = (_STOCK_EQUAL(before.view(torch.int32), candidate.view(torch.int32))
                    and _STOCK_EQUAL(before.view(torch.int32), after.view(torch.int32)))
                result = candidate if exact and elapsed * 1.05 < stock else before
                release_started = perf_counter_ns()
            finally:
                before = after = candidate = None
    except (RuntimeError, MemoryError) as error:
        if not entered and candidate_capacity_denied(error): return before
        raise
    accepted = exact and (elapsed + perf_counter_ns() - release_started) * 1.05 < stock
    with _COST_LOCK:
        _COST[key] = accepted
        if len(_COST) > 16: _COST.popitem(last=False)
    return result


_LANE_CODES = callback_code_tree((_lane.__code__, _split_score.__code__, maybe_resident_prefill_score.__code__))


def _query_quiet():
    return (torch.maximum is _STOCK_MAXIMUM
        and all(getattr(_STOCK_TENSOR, name) is operator for name, operator in _STAT_OPERATORS)
        and _quiet() and python_callbacks_clear(_QUERY_CODES, include_future_threads=True))


def _reference_statistics(maximum, mass, scores):
    # These are the original four outputs, with their full innermost key
    # extent and the original expression/order of every reduction.
    new_maximum = _STOCK_MAXIMUM(maximum, scores.amax(dim=-1, keepdim=True))
    correction = (maximum - new_maximum).exp()
    weights = (scores - new_maximum).exp()
    return new_maximum, correction, weights, correction * mass + weights.sum(dim=-1, keepdim=True)


def _query_lane(maximum, mass, scores, begin, end, inference):
    with torch.inference_mode(inference), torch.no_grad():
        return _reference_statistics(*(item[..., begin:end, :].contiguous() for item in (maximum, mass, scores)))


def _split_statistics(maximum, mass, scores):
    # TensorFold stages query-position owners over the same resident key
    # rows. Borrow only that lane boundary: our original ATen reducers stay
    # inside each lane and never mix work across two key tiles.
    end = scores.shape[-2]
    half = end // 2
    inference = torch.is_inference_mode_enabled()
    left = right = other = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="omni-prefill-query") as pool:
        try:
            other = pool.submit(_query_lane, maximum, mass, scores, half, end, inference)
            left = _query_lane(maximum, mass, scores, 0, half, inference)
            right = other.result()
            return tuple(_STOCK_CAT((first, last), dim=-2) for first, last in zip(left, right))
        finally:
            left = right = other = None


def maybe_resident_prefill_statistics(maximum, mass, scores, policy):
    """Try disjoint query lanes on one already-computed, already-masked tile."""
    if (any(type(item) is not _STOCK_TENSOR or item.dtype != torch.float32 or item.requires_grad
            or item.device.type != "cpu" or not item.is_contiguous() or item.data_ptr() % 32
            for item in (maximum, mass, scores))
            or scores.ndim != 4 or scores.shape[0] != 1 or scores.shape[1] not in (8, 16, 32)
            or scores.shape[-2] not in (64, 128, 256) or scores.shape[-1] not in (64, 128, 256)
            or tuple(maximum.shape) != (*scores.shape[:-1], 1) or mass.shape != maximum.shape
            or type(policy) is not _POLICY or type(policy).reserve_ram is not _RESERVE
            or "reserve_ram" in vars(policy) or not _reference_backend() or not _query_quiet()):
        return None
    key = (scores.shape, torch.is_inference_mode_enabled())
    with _COST_LOCK: chosen = _QUERY_COST.get(key)
    if chosen is False: return None
    # Any extra packed input slices, captured outputs and the alternate
    # reference pass stay inside the same prepaid worker/window lifetime.
    amount = _WORKER_RAM + 65536 + (5 * scores.numel() + 16 * maximum.numel()) * 4
    before = after = candidate = None
    if chosen is None:
        start = perf_counter_ns()
        before = _reference_statistics(maximum, mass, scores)
        first = perf_counter_ns() - start
    start = perf_counter_ns()
    entered = False
    try:
        with policy.reserve_ram(amount, "resident prefill query-lane staging", _optional_coalesced=True):
            entered = True
            if not _query_quiet(): return before
            if chosen is True: return _split_statistics(maximum, mass, scores)
            try:
                candidate = _split_statistics(maximum, mass, scores)
                measured = perf_counter_ns()
                after = _reference_statistics(maximum, mass, scores)
                elapsed, stock = measured - start, min(first, perf_counter_ns() - measured)
                exact = all(_STOCK_EQUAL(a.view(torch.int32), b.view(torch.int32))
                    and _STOCK_EQUAL(a.view(torch.int32), c.view(torch.int32)) for a, b, c in zip(before, candidate, after))
                # The calibration tile stays stock. A later matching tile
                # can only select the lanes after we have timed retirement.
                result = before
                release_started = perf_counter_ns()
            finally:
                before = after = candidate = None
    except (RuntimeError, MemoryError) as error:
        if not entered and candidate_capacity_denied(error): return before
        raise
    accepted = exact and (elapsed + perf_counter_ns() - release_started) * 1.05 < stock
    with _COST_LOCK:
        _QUERY_COST[key] = accepted
        if len(_QUERY_COST) > 16: _QUERY_COST.popitem(last=False)
    return result


_QUERY_CODES = callback_code_tree((_reference_statistics.__code__, _query_lane.__code__,
    _split_statistics.__code__, maybe_resident_prefill_statistics.__code__))
