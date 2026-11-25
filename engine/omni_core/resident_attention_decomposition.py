"""Independent mass and value work within one already-admitted, masked CPU tile."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

import torch

from . import prefill_head_lanes as lanes
from .execution_instrumentation import callback_code_tree, python_callbacks_clear
from .measured_cooperative_search import candidate_capacity_denied


_COST = OrderedDict()


def _quiet():
    return lanes._query_quiet() and python_callbacks_clear(_DECOMPOSITION_CODES, include_future_threads=True)


def _mass(correction, mass, weights):
    return correction * mass + weights.sum(dim=-1, keepdim=True)


def _mass_lane(correction, mass, weights, inference):
    with torch.inference_mode(inference), torch.no_grad():
        return _mass(correction, mass, weights)


def _value(correction, numerator, weights, values):
    # Keep the original zero-dropout multiply and full K MatMul unchanged.
    return correction * numerator + lanes._STOCK_MATMUL(weights * 1.0, values)


def _max_and_weights(maximum, scores):
    new_maximum = lanes._STOCK_MAXIMUM(maximum, scores.amax(dim=-1, keepdim=True))
    correction = (maximum - new_maximum).exp()
    return new_maximum, correction, (scores - new_maximum).exp()


def _original(maximum, mass, numerator, scores, values):
    new_maximum, correction, weights = _max_and_weights(maximum, scores)
    new_mass = _mass(correction, mass, weights)
    return new_maximum, new_mass, _value(correction, numerator, weights, values)


def _lookahead(maximum, mass, numerator, scores, values):
    # TensorFold csa2_attn's lookahead prepares independent work while the
    # current reduction runs. Here both own the *same* resident K range:
    # no speculative pager read, split key sums or partial-state merge.
    new_maximum, correction, weights = _max_and_weights(maximum, scores)
    pending = chosen = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="omni-attention-mass") as pool:
        try:
            pending = pool.submit(_mass_lane, correction, mass, weights, torch.is_inference_mode_enabled())
            chosen = _value(correction, numerator, weights, values)
            return new_maximum, pending.result(), chosen
        finally:
            pending = chosen = None  # Pool exit joins before the lease or tile retires.


def maybe_decompose_resident_tile(maximum, mass, numerator, scores, values, policy):
    tensors = (maximum, mass, numerator, scores, values)
    if (any(type(item) is not lanes._STOCK_TENSOR or item.device.type != "cpu" or item.dtype != torch.float32
            or item.requires_grad for item in tensors)
            or any(not item.is_contiguous() for item in tensors[:-1])
            or scores.ndim != 4 or scores.shape[0] != 1 or scores.shape[1] not in (8, 16, 32)
            or scores.shape[-2] not in (16, 32) or scores.shape[-1] not in (128, 256)
            or numerator.shape[-1] not in (64, 128, 256)
            or maximum.shape != (*scores.shape[:-1], 1) or mass.shape != maximum.shape
            or numerator.shape[:-1] != scores.shape[:-1]
            or values.shape != (*scores.shape[:2], scores.shape[-1], numerator.shape[-1])
            or values.stride(-1) != 1 or values.stride(-2) < values.shape[-1]
            or type(policy) is not lanes._POLICY or type(policy).reserve_ram is not lanes._RESERVE
            or "reserve_ram" in vars(policy) or not lanes._reference_backend() or not _quiet()):
        return None
    key = (scores.shape, numerator.shape[-1], values.stride(), torch.is_inference_mode_enabled())
    with lanes._COST_LOCK: chosen = _COST.get(key)
    if chosen is False: return None
    amount = lanes._WORKER_RAM + 65536 + 4 * (6 * scores.numel() + 8 * numerator.numel() + 9 * mass.numel())
    before = after = candidate = None
    if chosen is None:
        start = perf_counter_ns()
        before = _original(*tensors)
        stock_first = perf_counter_ns() - start
    start = perf_counter_ns()
    entered = False
    try:
        with policy.reserve_ram(amount, "resident attention decomposition", _optional_coalesced=True):
            entered = True
            if not _quiet(): return before
            if chosen is True: return _lookahead(*tensors)
            try:
                candidate = _lookahead(*tensors)
                measured = perf_counter_ns()
                after = _original(*tensors)
                elapsed, stock = measured - start, min(stock_first, perf_counter_ns() - measured)
                exact = all(lanes._STOCK_EQUAL(a.view(torch.int32), b.view(torch.int32))
                    and lanes._STOCK_EQUAL(a.view(torch.int32), c.view(torch.int32)) for a, b, c in zip(before, candidate, after))
                original = before  # The calibration tile uses stock; publish a winner only after retirement.
                release_started = perf_counter_ns()
            finally:
                before = after = candidate = None
    except (RuntimeError, MemoryError) as error:
        if not entered and candidate_capacity_denied(error): return before
        raise
    accepted = exact and (elapsed + perf_counter_ns() - release_started) * 1.05 < stock
    with lanes._COST_LOCK:
        _COST[key] = accepted
        if len(_COST) > 16: _COST.popitem(last=False)
    return original


_DECOMPOSITION_CODES = callback_code_tree((_mass.__code__, _mass_lane.__code__, _value.__code__,
    _max_and_weights.__code__, _original.__code__, _lookahead.__code__, maybe_decompose_resident_tile.__code__))
