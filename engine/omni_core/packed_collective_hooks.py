"""Scoped packed derivative deferral; no model import or weight master."""

from contextlib import contextmanager
from contextvars import ContextVar


_SINK = ContextVar("omni_packed_derivative_sink", default=None)
_OWNER = ContextVar("omni_packed_derivative_owner", default=None)


def current_packed_row_owner():
    return _OWNER.get()


def packed_derivative_collective_active():
    """Collective loss gradients are already globally normalized."""
    sink = _SINK.get()
    if sink is None: return False
    accepts = getattr(sink, "owns_derivative_owner", None)
    owner = _OWNER.get()
    # An explicit subtree scope must not change unrelated legacy owners'
    # normalization. Existing whole-model collectives keep their prior law.
    return True if owner is None or not callable(accepts) else bool(accepts(owner))


def current_packed_derivative_sink():
    return _SINK.get()


def capture_packed_derivative_binding(owner):
    """Capture only an explicitly issued actual-owner backward contract."""
    capture = getattr(_SINK.get(), "capture_backward_binding", None)
    return None if not callable(capture) else capture(owner)


@contextmanager
def activate_packed_derivative_binding(binding, owner):
    if binding is None:
        yield
        return
    from .basic_autograd import BasicBackwardBinding
    from .basic_table_learning import BasicTableBackwardBinding
    from .basic_gain_learning import BasicGainBackwardBinding
    from .basic_convolution_learning import BasicConvolutionBackwardBinding
    if type(binding) in (BasicBackwardBinding, BasicTableBackwardBinding, BasicGainBackwardBinding, BasicConvolutionBackwardBinding):
        with binding.activate(owner):
            yield
        return
    from .standard_regional_learning import StandardRegionalBackwardBinding
    if type(binding) is not StandardRegionalBackwardBinding:
        raise TypeError("packed backward has no exact issued callback binding")
    with binding.activate(owner):
        yield


@contextmanager
def packed_row_owner(module):
    token = _OWNER.set(module)
    try:
        yield
    finally:
        _OWNER.reset(token)


@contextmanager
def packed_derivative_sink(sink):
    token = _SINK.set(sink)
    try:
        yield
    finally:
        _SINK.reset(token)


def defer_packed_rows(packed, width, row_start, gradient, rate, scale,
                      row_stability=None, stability_strength=0.0):
    """Return None normally, or stage a derivative without local mutation.

    Collectives are deliberately NOT called inside backward: ranks can visit
    projections in different orders, and empty tail ranks visit none.
    """
    sink = _SINK.get()
    if sink is None:
        return None
    owner = _OWNER.get()
    if owner is None:
        raise RuntimeError("distributed packed derivative has no registered owner")
    return sink.stage(owner, packed, int(width), int(row_start), gradient,
                      float(rate), scale, row_stability, float(stability_strength))


def defer_packed_tile(packed, width, row_start, column_start, gradient, rate, scale,
                      row_stability=None, stability_strength=0.0):
    """Column-aware derivative staging; never expand a tile for a row sink."""
    sink = _SINK.get()
    if sink is None:
        return None
    owner = _OWNER.get()
    if owner is None:
        raise RuntimeError("distributed packed derivative has no registered owner")
    stage = getattr(sink, "stage_tile", None)
    if callable(stage):
        return stage(owner, packed, int(width), int(row_start), int(column_start), gradient,
                     float(rate), scale, row_stability, float(stability_strength))
    if column_start == 0 and gradient.shape[1] == width:
        return sink.stage(owner, packed, int(width), int(row_start), gradient,
                          float(rate), scale, row_stability, float(stability_strength))
    raise RuntimeError("packed derivative sink does not support bounded column tiles")


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
