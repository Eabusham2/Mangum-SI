"""Read-only official Python callback checks for optional exact execution.

No callback/tool registration, I/O, audit hook or SDK mutation happens here.
In particular, freeing a PEP669 tool does not prove that its LOCAL events
were cleared, so all six slots are queried on each supplied code object.
"""
from __future__ import annotations

import sys
import threading
import types


_VERSION = sys.version_info[:2]
_PROFILE, _TRACE = sys.getprofile, sys.gettrace
_FUTURE_PROFILE, _FUTURE_TRACE = getattr(threading, "getprofile", None), getattr(threading, "gettrace", None)
_FUTURE_PROFILE_CODE = getattr(_FUTURE_PROFILE, "__code__", None)
_FUTURE_TRACE_CODE = getattr(_FUTURE_TRACE, "__code__", None)
_MONITORING = getattr(sys, "monitoring", None)
_GET_EVENTS = None if _MONITORING is None else getattr(_MONITORING, "get_events", None)
_GET_LOCAL_EVENTS = None if _MONITORING is None else getattr(_MONITORING, "get_local_events", None)
_TOOLS = tuple(range(6))


def _sys_query(value, name):
    return (type(value) is types.BuiltinFunctionType and value.__module__ == "sys"
        and value.__name__ == name and value.__self__ is sys)


def _monitor_query(value, name):
    return (type(value) is types.BuiltinFunctionType and value.__module__ == "sys.monitoring"
        and value.__name__ == name and value.__self__ is _MONITORING)


def callback_code_tree(codes, *, limit=2048):
    """Bounded immutable nested-code metadata; never a callback-clear proof."""
    if (type(codes) not in (tuple, list) or type(limit) is not int or not 1 <= limit <= 8192
            or any(type(code) is not types.CodeType for code in codes)): return None
    try:
        pending, found = list(codes), {}
        while pending:
            code = pending.pop()
            if id(code) in found: continue
            if len(found) >= limit: return None
            found[id(code)] = code
            pending.extend(value for value in code.co_consts if type(value) is types.CodeType)
        return tuple(found.values())
    except MemoryError:
        return None


def python_callbacks_clear(codes, *, include_future_threads=False):
    """Fresh clear proof for known skipped/caller code, otherwise False.

    Callers supply the actual original code closure, not serialized names or
    a get_tool() inventory. This does not authenticate unknown custom code or
    claim that current-thread APIs can inspect arbitrary other threads.
    """
    if type(codes) not in (tuple, list) or type(include_future_threads) is not bool: return False
    if any(type(code) is not types.CodeType for code in codes): return False
    try:
        if (sys.getprofile is not _PROFILE or sys.gettrace is not _TRACE
                or not _sys_query(_PROFILE, "getprofile") or not _sys_query(_TRACE, "gettrace")
                or _PROFILE() is not None or _TRACE() is not None): return False
        if include_future_threads:
            if (_FUTURE_PROFILE_CODE is None or _FUTURE_TRACE_CODE is None
                    or getattr(threading, "getprofile", None) is not _FUTURE_PROFILE
                    or getattr(threading, "gettrace", None) is not _FUTURE_TRACE
                    or _FUTURE_PROFILE.__code__ is not _FUTURE_PROFILE_CODE
                    or _FUTURE_TRACE.__code__ is not _FUTURE_TRACE_CODE
                    or _FUTURE_PROFILE() is not None or _FUTURE_TRACE() is not None): return False
        if _VERSION < (3, 12):
            return getattr(sys, "monitoring", None) is None
        # Older runtimes have no local masks, so avoid this allocation there.
        # CodeType equality is structural; distinct but equal objects can
        # have different local instrumentation. Deduplicate by identity only.
        unique = tuple({id(code): code for code in codes}.values())
        if (not unique or type(_MONITORING) is not types.ModuleType or _MONITORING.__name__ != "sys.monitoring"
                or getattr(sys, "monitoring", None) is not _MONITORING
                or getattr(_MONITORING, "get_events", None) is not _GET_EVENTS
                or getattr(_MONITORING, "get_local_events", None) is not _GET_LOCAL_EVENTS
                or not _monitor_query(_GET_EVENTS, "get_events")
                or not _monitor_query(_GET_LOCAL_EVENTS, "get_local_events")): return False
        for tool in _TOOLS:
            events = _GET_EVENTS(tool)
            if type(events) is not int or events != 0: return False
            for code in unique:
                local = _GET_LOCAL_EVENTS(tool, code)
                if type(local) is not int or local != 0: return False
        return True
    except InterruptedError:
        raise
    except Exception:
        return False  # Unknown official-query state retains ordinary work.


# Original official-query callees/aliases are available before an optional
# consumer invokes any observer query, not first captured from a live caller.
_QUERY_DEFINITIONS = tuple((name, value, value.__code__, value.__defaults__, value.__kwdefaults__,
    () if value.__kwdefaults__ is None else tuple(value.__kwdefaults__.items()), value.__closure__)
    for name, value in tuple(globals().items()) if type(value) is types.FunctionType and value.__module__ == __name__)
_QUERY_ALIASES = tuple((name, value) for name, value in tuple(globals().items())
    if name in ("_PROFILE", "_TRACE", "_MONITORING", "_GET_EVENTS", "_GET_LOCAL_EVENTS", "_FUTURE_PROFILE", "_FUTURE_TRACE", "_TOOLS"))

if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
