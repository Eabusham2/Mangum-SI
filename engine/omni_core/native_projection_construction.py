"""Task-local native projection construction; ordinary constructors stay local.

Only an explicit trusted Python construction scope can replace eligible native
leaves. No global class aliases are changed, no saved document supplies a
callable, and no context survives scope exit or crosses into another thread.
The returned module must be a different concrete representation, otherwise
Python would run the old constructor over its new state.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


_FACTORY = ContextVar("omni_explicit_native_projection_construction", default=None)


def finish_native_slow_execution(snapshot):
    """Ordinary snapshots return immediately, without importing Ultra."""
    if not getattr(snapshot, "_ultra_native_slow_snapshot", False): return
    from .ultra_slow_state_snapshot import UltraSlowStateSnapshot
    if type(snapshot) is not UltraSlowStateSnapshot:
        raise TypeError("native slow completion requires the exact Ultra snapshot")
    snapshot.finish_execution()


@contextmanager
def native_projection_construction(factory):
    if not callable(getattr(factory, "construct", None)):
        raise TypeError("native projection construction needs an explicit trusted factory")
    if _FACTORY.get() is not None:
        raise RuntimeError("native projection construction scopes cannot overlap")
    token = _FACTORY.set(factory)
    try:
        yield factory
    finally:
        _FACTORY.reset(token)


def construct_native_projection(native_type, arguments, keywords):
    factory = _FACTORY.get()
    if factory is None:
        return NotImplemented
    # Imported only in an explicit new-representation scope. The ordinary
    # constructor path neither imports Ultra nor scans its owner registry.
    from torch import nn
    result = factory.construct(native_type, arguments, keywords)
    if not isinstance(result, nn.Module) or isinstance(result, native_type):
        raise TypeError("native projection factory returned an invalid replacement representation")
    return result


def construct_native_column_table(native_type, arguments, keywords):
    """Optional named table seam; absent backends retain their old path.

    Only the actual Basic backend implements this hook. Ordinary/Ultra table
    construction still builds its own existing projection and initializer.
    """
    factory = _FACTORY.get()
    if factory is None: return NotImplemented
    construct = getattr(factory, "construct_column_table", None)
    if construct is None: return NotImplemented
    result = construct(native_type, arguments, keywords)
    from .basic_tables import BasicColumnCodebook, require_basic_table
    if type(result) is BasicColumnCodebook:
        require_basic_table(result, kind="column-codebook")
        return result
    from .mini_native_modalities import _MiniModalityFactory
    from .mini_native_tables import MiniNativeColumnCodebook
    if type(factory) is _MiniModalityFactory and type(result) is MiniNativeColumnCodebook:
        factory.require_column(result)
        return result
    raise TypeError("native column-table backend returned another representation")


def construct_native_temporal_view(native_type, arguments, keywords):
    """Optional exact temporal constructor; ordinary/Ultra fall through."""
    factory = _FACTORY.get()
    construct = None if factory is None else getattr(factory, "construct_temporal", None)
    if construct is None: return NotImplemented
    result = construct(native_type, arguments, keywords)
    from .basic_liquid import BasicCfCCell, require_basic_cfc
    from .basic_ltc import BasicLTCCell, require_basic_ltc
    if type(result) is BasicCfCCell: require_basic_cfc(result)
    elif type(result) is BasicLTCCell: require_basic_ltc(result)
    else: raise TypeError("temporal backend returned another unsupported representation")
    return result


def construct_native_router_view(native_type,arguments,keywords):
    """Closed optional Basic composite; old/Ultra constructors fall through."""
    factory=_FACTORY.get();construct=None if factory is None else getattr(factory,"construct_router",None)
    if construct is None:return NotImplemented
    result=construct(native_type,arguments,keywords)
    from .basic_router import BasicAssociativeSpikingRouter,require_basic_router_view
    if type(result)is not BasicAssociativeSpikingRouter:raise TypeError("router backend returned another concrete representation")
    require_basic_router_view(result);return result


def initialize_native_projection(view, *, level):
    """Only the current unpublished backend may initialize its fresh leaf.

    Returning False keeps the ordinary constructor's existing initialization
    path; no learned/adopted owner or serialized callback is accepted here.
    """
    factory = _FACTORY.get()
    if factory is None:
        return False
    initialize = getattr(factory, "initialize_fresh_projection", None)
    if not callable(initialize):
        raise TypeError("explicit native backend lacks a fresh projection initializer")
    initialize(view, level=level)
    return True


def construct_native_recurrence(native_type, arguments, keywords):
    """Separate learned-owner construction, never a projection placeholder.

    An explicit backend must own the returned recurrence's full lifetime and
    audit its exact learned-owner registry. Ordinary construction does not
    import Torch or Ultra from this helper.
    """
    factory = _FACTORY.get()
    if factory is None:
        return NotImplemented
    construct = getattr(factory, "construct_recurrence", None)
    if not callable(construct):
        raise TypeError("explicit native backend lacks an owned recurrence adapter")
    from torch import nn
    result = construct(native_type, arguments, keywords)
    if not isinstance(result, nn.Module) or isinstance(result, native_type):
        raise TypeError("native recurrence factory returned an invalid replacement representation")
    return result


def construct_native_substrate(native_type, arguments, keywords):
    """Explicit plain memory owner; it must join the same tree lifetime."""
    factory = _FACTORY.get()
    if factory is None:
        return NotImplemented
    construct = getattr(factory, "construct_substrate", None)
    if not callable(construct):
        raise TypeError("explicit native backend lacks an owned substrate adapter")
    result = construct(native_type, arguments, keywords)
    from .ultra_substrate import UltraNeuralSubstrate
    if type(result) is not UltraNeuralSubstrate:
        raise TypeError("native substrate factory returned an invalid learned owner")
    return result


def construct_native_cortical_region(width, *, best_pick_enabled=True):
    """Attach a real owned six-role scaffold only in explicit Ultra scope."""
    factory = _FACTORY.get()
    if factory is None:
        return None
    construct = getattr(factory, "construct_cortical_region", None)
    if not callable(construct):
        raise TypeError("explicit native backend lacks an owned cortical adapter")
    result = construct(width, best_pick_enabled=best_pick_enabled)
    if result is None:
        from .mini_native_decoder import _MiniDecoderFactory
        if type(factory) is _MiniDecoderFactory:
            factory.require_plain_end(width)
            return None
    from .ultra_torch_cortex import UltraTorchCorticalRegion
    if type(result) is not UltraTorchCorticalRegion:
        raise TypeError("native cortical factory returned an invalid learned region")
    return result


def native_neural_activity(method):
    """Ordinary activity is unchanged; explicit Ultra uses collective locks."""
    @wraps(method)
    def invoke(module, *arguments, **keywords):
        if "_ultra_native_activity_lock" not in module.__dict__:
            return method(module, *arguments, **keywords)
        from .ultra_native_neural_state import activity_boundary
        with activity_boundary(module):
            return method(module, *arguments, **keywords)
    return invoke


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
