"""Optional startup-owned CPython witness for the bounded JSONL fast lane.

Importing this module does not resolve any C symbols. The worker binds once
before requests on a qualified runtime; unknown runtimes retain literal I/O.
"""
from __future__ import annotations

from functools import partial
from itertools import starmap
import os
import sys
import threading
from types import BuiltinFunctionType, CodeType, FunctionType


PROFILE, TRACE = sys.getprofile, sys.gettrace
# Binding through C partial avoids the direct C-call event from invoking the
# very observer query we use to decide whether to leave the caller alone.
profile = partial(PROFILE)
trace = partial(TRACE)
monitor = getattr(sys, "monitoring", None)
events = getattr(monitor, "get_events", None)
local = getattr(monitor, "get_local_events", None)
slots = (0, 1, 2, 3, 4, 5)
legacy = sys.version_info < (3, 12)
any_event, map_event, map_local = any, map, starmap
baseline_len, baseline_ord = len, ord
_future_profile, _future_trace = threading.getprofile, threading.gettrace
_FUTURE = (_future_profile.__code__, _future_trace.__code__)


def _official(value, owner, name):
    return type(value) is BuiltinFunctionType and value.__self__ is owner and value.__name__ == name


_official_thread_probes = _official(PROFILE, sys, "getprofile") and _official(TRACE, sys, "gettrace")
_official_monitor = _official(events, monitor, "get_events") and _official(local, monitor, "get_local_events")
_witness = None
_argument_witnesses = None


def _stock_runtime():
    # Other platforms/patch releases have no packaged-parser evidence yet.
    return (sys.implementation.name == "cpython" and sys.platform == "darwin" and sys.byteorder == "little"
            and os.uname().machine == "arm64" and sys.version_info[:3] in ((3, 11, 9), (3, 12, 14))
            and (legacy and getattr(sys, "monitoring", None) is None or _official_monitor))


class _CodeWitness:
    __slots__ = ("read", "args", "result", "kind")

    def __init__(self, read, args, result):
        self.read, self.args, self.result, self.kind = read, args, result, type(read)

    def ready(self):
        return (type(self.read) is self.kind and self.read.argtypes is self.args
                and self.read.restype is self.result and self.read.errcheck is None)

    def matches(self, function, expected_address):
        # The expected code object remains held by its owning source module.
        # The borrowed address is compared only, never dereferenced or owned.
        return (self.ready() and type(function) is FunctionType
                and self.read(function) == expected_address)


def initialize_at_worker_startup():
    """Optional setup; never called by a parser request or decoder thread."""
    global _witness, _argument_witnesses
    if _witness is not None:
        return _witness.ready()
    if (not _stock_runtime() or not _official_thread_probes
            or threading.current_thread() is not threading.main_thread()
            or sys.getprofile is not PROFILE or sys.gettrace is not TRACE
            or profile() is not None or trace() is not None
            or threading.getprofile is not _future_profile or threading.gettrace is not _future_trace
            or _future_profile.__code__ is not _FUTURE[0] or _future_trace.__code__ is not _FUTURE[1]
            or _future_profile() is not None or _future_trace() is not None
            or not legacy and (getattr(sys, "monitoring", None) is not monitor or monitor.get_events is not events
                or monitor.get_local_events is not local or any_event(map_event(events, slots)))):
        return False
    try:
        import ctypes
        # Indexing gives a fresh binding and leaves the shared pythonapi
        # attribute/signature untouched. PyDLL retains the interpreter lock.
        read = ctypes.pythonapi["PyFunction_GetCode"]
        args = (ctypes.py_object,)
        read.argtypes, read.restype = args, ctypes.c_void_p
        candidate = _CodeWitness(read, args, ctypes.c_void_p)
        def check(): return None
        actual = check.__code__
        if type(actual) is not CodeType or not candidate.matches(check, id(actual)):
            return False
    except InterruptedError:
        raise
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, MemoryError):
        return False  # Refused/absent optional binding has no parser effect.
    _witness = candidate
    if sys.version_info[:3] == (3, 11, 9):
        # These are separate optional readers. A missing or refused symbol
        # cannot remove the already qualified parser code witness above.
        try:
            readers = []
            for symbol in ("PyFunction_GetDefaults", "PyFunction_GetKwDefaults"):
                read = ctypes.pythonapi[symbol]
                read.argtypes, read.restype = args, ctypes.c_void_p
                readers.append(_CodeWitness(read, args, ctypes.c_void_p))
            def arguments(value=None, *, keyword=None): return None
            if (readers[0].matches(arguments, id(arguments.__defaults__))
                    and readers[1].matches(arguments, id(arguments.__kwdefaults__))
                    and all(reader.matches(check, None) for reader in readers)):
                _argument_witnesses = tuple(readers)
        except InterruptedError:
            raise
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, MemoryError):
            pass  # Optional argument witness is not available; callers stay literal.
    return True


def configured():
    """Known startup result only; never probes the C loader live."""
    return _witness is not None


def matches(function, expected_address):
    witness = _witness
    return type(witness) is _CodeWitness and witness.matches(function, expected_address)


def matches_defaults(function, expected_address):
    """Compare pinned default identity without a request-time Python getattr audit."""
    witnesses = _argument_witnesses
    return type(witnesses) is tuple and witnesses[0].matches(function, expected_address)


def matches_kwdefaults(function, expected_address):
    """Borrowed address only; callers still verify immutable pinned contents."""
    witnesses = _argument_witnesses
    return type(witnesses) is tuple and witnesses[1].matches(function, expected_address)


def observer_pairs(*functions):
    """Definition-time metadata for the caller's inline mode check."""
    pending = [item.__code__ for item in functions]
    found = {}
    while pending:
        code = pending.pop()
        if id(code) not in found:
            found[id(code)] = code
            pending.extend(item for item in code.co_consts if type(item) is CodeType)
    return tuple((slot, code) for slot in slots for code in found.values())


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
