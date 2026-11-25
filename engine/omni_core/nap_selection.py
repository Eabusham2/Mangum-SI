"""Published GREATS selection math for an explicitly requested Nap.

Wang et al., NeurIPS 2024, section 4.2, Algorithm 1:
https://openreview.net/pdf?id=232VcN8tSx

This implements its identity-Hessian specialization: initialize each score as
eta * <g_i, g_dev>; after choosing j, subtract eta**2 * <g_i, g_j> from each
remaining score. It is not gradient-norm ranking. Sleep (Behrouz et al.,
arXiv:2606.03979v2, section 3.4) cites GREATS but does not specify how its
gradient vector becomes a scalar. Choosing this published specialization is
an explicit integration choice, not a claim about Google's hidden recipe.
The additional uniform samples implement Sleep's separate diversity samples.

The caller supplies real same-snapshot derivative products. Selection/dev
targets influence learning and MUST be distinct from final promotion holdouts.
This pure selector cannot authenticate those sources or prove a supplied row
is a Gram matrix. Native callers must capture derivatives WITHOUT updating
packed weights; ordinary autograd over named parameters is insufficient.

No model, runtime, RNG, or default hyperparameter is created here. Workspace is
O(N + k + b), not O(N**2): gram_row supplies only each needed row, possibly as
an iterator. Callers admit that workspace through their existing RCC boundary
and provide a run-owned random index callback. Cancellation/failure publishes
no selection; the caller owns rollback of any externally supplied RNG state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable, Iterable, Optional, Tuple


SELECTION_METHOD = "greats-algorithm-1-identity-hessian+uniform-remainder-v1"


@dataclass(frozen=True)
class NapSelection:
    greedy_indices: Tuple[int, ...]
    random_indices: Tuple[int, ...]
    greedy_scores: Tuple[float, ...]

    @property
    def selected_indices(self) -> Tuple[int, ...]:
        return self.greedy_indices + self.random_indices


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + " must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(label + " must be representable as a finite double") from error
    if not math.isfinite(result):
        raise ValueError(label + " must be finite")
    return result


def _check_cancel(cancelled):
    if cancelled is None:
        return
    result = cancelled()
    if type(result) is not bool:
        raise ValueError("Nap cancellation callback must return a boolean")
    if result:
        raise InterruptedError("Nap dream selection cancelled")


def select_nap_dreams(
    alignment: Iterable[Real],
    gram_row: Optional[Callable[[int], Iterable[Real]]],
    *,
    learning_rate: float,
    top_k: int,
    random_count: int,
    rng: Optional[Callable[[int], int]],
    cancelled: Optional[Callable[[], bool]] = None,
) -> NapSelection:
    """Select GREATS candidates, then uniform remaining candidates.

    ``alignment[i]`` is <g_i, g_dev>, with one consistent derivative/loss
    normalization across candidates and development targets. ``gram_row(j)``
    yields exactly N values <g_j, g_i>. Rows are requested only while another
    greedy choice remains; the final pick requires no subsequent correction.
    All arithmetic is Python double precision. Equal scores select the lower
    original index. Negative alignment and off-diagonal products are valid.

    ``rng(stop)`` must draw a uniform integer in [0, stop), using caller-owned
    randomness (for example, a private Random instance's bound randrange).
    A partial Fisher-Yates draw selects ``random_count`` distinct non-greedy
    candidates. No random callback runs when random_count is zero. Counts may
    be zero, but never silently clamp, repeat, or exceed the available pool.
    """
    for name, value in (("top_k", top_k), ("random_count", random_count)):
        if type(value) is not int or value < 0:
            raise ValueError("Nap " + name + " must be a nonnegative integer")
    if cancelled is not None and not callable(cancelled):
        raise ValueError("Nap cancellation callback must be callable")
    if gram_row is not None and not callable(gram_row):
        raise ValueError("Nap Gram row source must be callable")
    if top_k > 1 and gram_row is None:
        raise ValueError("Nap multiple greedy choices require Gram rows")
    if rng is not None and not callable(rng):
        raise ValueError("Nap RNG must be a caller-owned random index callback")
    if random_count and rng is None:
        raise ValueError("Nap random diversity requires a caller-owned RNG")
    rate = _finite(learning_rate, "Nap learning rate")
    if rate <= 0:
        raise ValueError("Nap learning rate must be positive")
    square_rate = rate * rate
    if top_k > 1 and (not math.isfinite(square_rate) or square_rate == 0):
        raise ValueError("Nap squared learning rate overflows or underflows double precision")
    _check_cancel(cancelled)
    try:
        source = iter(alignment)
    except TypeError as error:
        raise ValueError("Nap alignment must be an iterable of gradient products") from error
    scores = []
    try:
        for index, value in enumerate(source):
            if index % 1024 == 0:
                _check_cancel(cancelled)
            scores.append(_finite(rate * _finite(value, "Nap alignment"), "Nap scaled alignment"))
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()
    count = len(scores)
    if top_k + random_count > count:
        raise ValueError("Nap requested selection exceeds the candidate count")
    available = [True] * count
    selected, selected_scores = [], []
    sentinel = object()
    for ordinal in range(top_k):
        _check_cancel(cancelled)
        chosen = None
        for index in range(count):
            if index % 1024 == 0:
                _check_cancel(cancelled)
            if available[index] and (chosen is None or scores[index] > scores[chosen]):
                chosen = index
        # Count validation and availability guarantee an actual remaining item.
        assert chosen is not None
        selected.append(chosen)
        selected_scores.append(scores[chosen])
        available[chosen] = False
        if ordinal + 1 == top_k:
            break
        _check_cancel(cancelled)
        try:
            row = iter(gram_row(chosen))
        except TypeError as error:
            raise ValueError("Nap Gram row must be an iterable") from error
        try:
            for index in range(count):
                if index % 1024 == 0:
                    _check_cancel(cancelled)
                raw = next(row, sentinel)
                if raw is sentinel:
                    raise ValueError("Nap Gram row is shorter than the candidate count")
                product = _finite(raw, "Nap Gram product")
                if index == chosen and product < 0:
                    raise ValueError("Nap Gram diagonal must be nonnegative")
                if available[index]:
                    correction = _finite(square_rate * product, "Nap Gram correction")
                    scores[index] = _finite(scores[index] - correction, "Nap corrected score")
            if next(row, sentinel) is not sentinel:
                raise ValueError("Nap Gram row exceeds the candidate count")
        finally:
            # A streamed row can borrow an admitted native derivative tile.
            # Return that iterator's lifetime on errors as well as exhaustion.
            close = getattr(row, "close", None)
            if callable(close):
                close()
    random_indices = []
    if random_count:
        remaining = [index for index, present in enumerate(available) if present]
        for _ in range(random_count):
            _check_cancel(cancelled)
            position = rng(len(remaining))
            if type(position) is not int or not 0 <= position < len(remaining):
                raise ValueError("Nap RNG returned an invalid candidate index")
            random_indices.append(remaining[position])
            remaining[position] = remaining[-1]
            remaining.pop()
    _check_cancel(cancelled)
    return NapSelection(tuple(selected), tuple(random_indices), tuple(selected_scores))


__all__ = ["NapSelection", "SELECTION_METHOD", "select_nap_dreams"]
