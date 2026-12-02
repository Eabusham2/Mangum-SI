"""Read-only qualification for one warmed Standard Metal projection."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import gc
import signal
import sys
import threading
from types import BuiltinFunctionType


_AUDIT = sys.audit
_SIGNAL = signal.getsignal
_IDENT = threading.get_ident
_GC_ENABLED = gc.isenabled
_CURRENT_FRAMES = sys._current_frames
_BOUNDARY = None
_LIVE_DECODE = ContextVar("omni_standard_metal_stdio_decode", default=None)
_DECODE_METHODS = frozenset({"chat", "resume_chat", "resume_inherited_chat"})


@contextmanager
def live_decode_dispatch(method, control, reporter, signum, cancel_handler):
    """Bind the worker's actual control actors, not threads with matching names."""
    if type(method) is not str or method not in _DECODE_METHODS:
        yield
        return
    if type(control) is not threading.Thread or reporter is not None and type(reporter) is not threading.Thread:
        yield
        return
    token = _LIVE_DECODE.set((control, reporter, signum, cancel_handler))
    try:
        yield
    finally:
        _LIVE_DECODE.reset(token)


def _audit_delivery_clear():
    # Pinned CPython 3.11.9 sysmodule.c: sys.audit returns *before* validating
    # the event argument only when should_audit is false. None cannot become
    # an event, including when a native hook or DTrace enable delivery. No
    # hook is registered, called, introspected, or taken out of the chain.
    if (sys.audit is not _AUDIT or type(_AUDIT) is not BuiltinFunctionType
            or _AUDIT.__self__ is not sys or _AUDIT.__name__ != "audit"):
        return False
    try:
        return _AUDIT(None) is None
    except TypeError:
        return False


class _InterpreterBoundary:
    def __init__(self, api, pointer, owner, signals):
        self.owner, self.signals, self.bindings = owner, signals, []
        for name, args in (("PyInterpreterState_Main", ()), ("PyInterpreterState_Head", ()),
                ("PyThreadState_Get", ()), ("PyInterpreterState_ThreadHead", (pointer,)),
                ("PyThreadState_Next", (pointer,))):
            reader = api[name]
            reader.argtypes, reader.restype = args, pointer
            self.bindings.append((reader, type(reader), args, pointer))
        self.bindings = tuple(self.bindings)

    def owned_thread_state(self):
        if (threading.get_ident is not _IDENT or _IDENT() != self.owner
                or any(type(reader) is not kind or reader.argtypes is not args
                    or reader.restype is not result or reader.errcheck is not None
                    for reader, kind, args, result in self.bindings)):
            return None
        main, head, current, first_thread, next_thread = (row[0] for row in self.bindings)
        interpreter = main()
        thread = current()
        # PyDLL keeps the interpreter lock for each C query. Only compare
        # borrowed addresses; never dereference another thread's state.
        if interpreter is None or thread is None or head() != interpreter:
            return None
        return interpreter, thread, first_thread, next_thread

    def exclusive(self):
        state = self.owned_thread_state()
        if state is None:
            return False
        interpreter, thread, first_thread, next_thread = state
        return next_thread(thread) is None and first_thread(interpreter) == thread


def initialize_at_worker_startup():
    """Bind the optional witness on the actual stock startup thread."""
    global _BOUNDARY
    if _BOUNDARY is not None:
        return True
    from .model import _metal_decode_profile
    if (not _metal_decode_profile() or threading.current_thread() is not threading.main_thread()
            or not _audit_delivery_clear()):
        return False
    try:
        import ctypes
        import sysconfig
        # A DTrace-capable build can gain a probe without a Python peer.
        # Unknown frozen build configuration does not authorize the skip.
        has_dtrace = sysconfig.get_config_var("WITH_DTRACE")
        if type(has_dtrace) is not int or has_dtrace != 0:
            return False
        signals = tuple(sorted(signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}))
        _BOUNDARY = _InterpreterBoundary(ctypes.pythonapi, ctypes.c_void_p, _IDENT(), signals)
    except InterruptedError:
        raise
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, MemoryError):
        return False
    return True


def single_launch_allowed():
    boundary = _BOUNDARY
    if (type(boundary) is not _InterpreterBoundary or gc.isenabled is not _GC_ENABLED
            or gc.callbacks or signal.getsignal is not _SIGNAL):
        return False
    live = _LIVE_DECODE.get()
    if live is None:
        if _GC_ENABLED() or any(_SIGNAL(number) not in (signal.SIG_DFL, signal.SIG_IGN, signal.default_int_handler)
                                for number in boundary.signals):
            return False
        return boundary.exclusive() and _audit_delivery_clear()
    from .trusted_backend_extensions import ordinary_native_observers_qualified
    from .execution_instrumentation import python_callbacks_clear
    control, reporter, signum, cancel_handler = live
    # In the stock worker these two actors update control queues, cancel flags
    # and independent telemetry. Learned writes stay on the serial dispatch
    # thread. Keep that separation, original signal delivery and ordinary GC.
    # A plug-in, foreign host callback or another Python actor keeps stock rows.
    if (boundary.owned_thread_state() is None or not ordinary_native_observers_qualified()
            or not python_callbacks_clear((), include_future_threads=True) or not _audit_delivery_clear()
            or sys._current_frames is not _CURRENT_FRAMES or _SIGNAL(signum) is not cancel_handler):
        return False
    if any(number != signum and _SIGNAL(number) not in (signal.SIG_DFL, signal.SIG_IGN, signal.default_int_handler)
           for number in boundary.signals):
        return False
    peers = {thread.ident for thread in (control, reporter) if thread is not None}
    current = set(_CURRENT_FRAMES())  # Never retain a frame back to this call.
    return control.ident in current and current <= {boundary.owner, *peers}
