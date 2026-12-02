"""Owned rollback journals for actual Torch mode/TLS transitions.

Only stock push/pop/enter/exit APIs change Torch state. Journals may repair
their OWN saved-flag deques after a partial stock transition; no Torch global
is assigned, replaced or patched here. Unknown stacks quarantine further
Ultra execution and retain the exact original-thread cleanup owner.
"""
from collections import deque
import threading

import torch
import torch.overrides as functions
import torch.utils._python_dispatch as dispatch


LOCK = threading.RLock()
_QUARANTINED = set()
_FLAGS = (
    ("old_dispatch_mode_flags", "_is_in_torch_dispatch_mode"),
    ("old_non_infra_dispatch_mode_flags", "_is_in_non_infra_torch_dispatch_mode"),
    ("old_without_ignore_compile_internals_dispatch_mode_flags", "_is_in_any_mode_without_ignore_compile_internals"),
)
_DENTER, _DEXIT = dispatch.TorchDispatchMode.__enter__, dispatch.TorchDispatchMode.__exit__
_FENTER, _FEXIT = functions.TorchFunctionMode.__enter__, functions.TorchFunctionMode.__exit__
_DSTACK, _FSTACK, _DPUSH = dispatch._get_current_dispatch_mode_stack, functions._get_current_function_mode_stack, dispatch._push_mode
_GRAD = torch.autograd.set_multithreading_enabled
_GINIT, _GENTER, _GEXIT, _GREAD = _GRAD.__init__, _GRAD.__enter__, _GRAD.__exit__, torch._C._is_multithreading_enabled
_PINS = tuple((namespace, name, value, getattr(value, "__code__", None)) for namespace, name, value in (
    (vars(dispatch.TorchDispatchMode), "__enter__", _DENTER), (vars(dispatch.TorchDispatchMode), "__exit__", _DEXIT),
    (vars(functions.TorchFunctionMode), "__enter__", _FENTER), (vars(functions.TorchFunctionMode), "__exit__", _FEXIT),
    (vars(dispatch), "_get_current_dispatch_mode_stack", _DSTACK),
    (vars(functions), "_get_current_function_mode_stack", _FSTACK), (vars(dispatch), "_push_mode", _DPUSH),
    (vars(_GRAD), "__init__", _GINIT), (vars(_GRAD), "__enter__", _GENTER), (vars(_GRAD), "__exit__", _GEXIT),
    (vars(torch._C), "_is_multithreading_enabled", _GREAD)))
_PINS += tuple((namespace, name, namespace.get(name), getattr(namespace.get(name), "__code__", None))
    for namespace, names in (
        (vars(dispatch), ("_pop_mode", "_push_on_torch_dispatch_stack", "_pop_torch_dispatch_stack",
            "_len_torch_dispatch_stack", "_get_dispatch_stack_at", "set_is_in_mode_without_ignore_compile_internals")),
        (vars(functions), ("_push_mode", "_pop_mode", "_push_on_torch_function_stack", "_pop_torch_function_stack",
            "_len_torch_function_stack", "_get_function_stack_at")),
        (vars(torch._C), ("_set_multithreading_enabled",))) for name in names)


class UltraActivityCleanupError(RuntimeError):
    def __init__(self, owner, cause, operation=None):
        self.retirement_owner, self.cleanup_error, self.operation_error = owner, cause, operation
        super().__init__("Ultra Torch activity retains its original-thread mode/TLS cleanup custody")


def require_runtime():
    if any(value is None or namespace.get(name) is not value or getattr(value, "__code__", None) is not code
            for namespace, name, value, code in _PINS):
        raise RuntimeError("Ultra activity lifecycle has changed stock Torch transition APIs")
    if any(name not in _DENTER.__code__.co_names or name not in _DEXIT.__code__.co_names for name, _global in _FLAGS):
        raise RuntimeError("Ultra activity lifecycle lacks its closed stock saved-flag protocol")
    if any(type(vars(dispatch).get(name)) is not bool for _field, name in _FLAGS):
        raise RuntimeError("Ultra activity lifecycle has unknown Torch mode-presence state")


def require_clean():
    require_runtime()
    with LOCK:
        if _QUARANTINED:
            owner = next(iter(_QUARANTINED))
            raise UltraActivityCleanupError(owner, RuntimeError("a prior native mode transition requires explicit cleanup"))


def retain(owner, cause, operation=None):
    with LOCK: _QUARANTINED.add(owner)
    return UltraActivityCleanupError(owner, cause, operation)


def retired(owner):
    with LOCK: _QUARANTINED.discard(owner)


def _same(left, right):
    return len(left) == len(right) and all(a is b for a, b in zip(left, right))


class ModeLease:
    """One actual scope entry, including a failed transition's saved state."""
    def __init__(self, mode, *, function=False):
        require_runtime()
        self.mode, self.function, self.thread = mode, function, threading.get_ident()
        self.stack = tuple((_FSTACK if function else _DSTACK)())
        self.flags = () if function else tuple((field, tuple(getattr(mode, field)), vars(dispatch)[name])
            for field, name in _FLAGS)
        if any(type(getattr(mode, field)) is not deque for field, _prefix, _prior in self.flags):
            raise RuntimeError("Ultra activity requires stock scope-owned saved-flag deques")
        self.attempted, self.done = False, False

    def _thread(self):
        if threading.get_ident() != self.thread:
            raise RuntimeError("a Torch TLS cleanup journal cannot move to another thread")
        require_runtime()

    def enter(self):
        with LOCK:
            self._thread()
            self.attempted = True  # Publish custody BEFORE a stock push can take effect.
            (_FENTER if self.function else _DENTER)(self.mode)
            if not _same(tuple((_FSTACK if self.function else _DSTACK)()), (*self.stack, self.mode)):
                raise RuntimeError("stock Torch mode entry returned a different actual TLS stack")

    def _flags_ready(self):
        for field, prefix, prior in self.flags:
            values = getattr(self.mode, field)
            if type(values) is not deque or len(values) not in (len(prefix), len(prefix) + 1):
                raise RuntimeError("Ultra rollback cannot infer a foreign saved-flag stack")
            if tuple(values)[:len(prefix)] != prefix:
                raise RuntimeError("Ultra rollback lost its original scope-owned flag prefix")
            if len(values) == len(prefix):
                # Stock enter/exit may have stopped between its independent
                # deque operations. Only this journal's own trailing record
                # is completed, so stock __exit__ remains the sole restorer.
                values.append(prior)
            elif values[-1] is not prior:
                raise RuntimeError("Ultra rollback will not replace another saved mode-presence value")

    def close(self):
        with LOCK:
            if self.done: return
            self._thread()
            if not self.attempted:
                self.done = True
                return
            stack = tuple((_FSTACK if self.function else _DSTACK)())
            own = _same(stack, (*self.stack, self.mode))
            baseline = _same(stack, self.stack)
            if not own and not baseline:
                raise RuntimeError("Ultra rollback refuses to pop an unproven or foreign Torch mode")
            if self.function:
                if own: _FEXIT(self.mode, None, None, None)
            else:
                restored = baseline and all(tuple(getattr(self.mode, field)) == prefix
                    and vars(dispatch)[global_name] is prior
                    for (field, prefix, prior), (_field, global_name) in zip(self.flags, _FLAGS))
                if not restored:
                    # A failed stock enter can modify flags before pushing.
                    # Balance ONLY this proven attempt with a real own TLS
                    # push, then let stock __exit__ restore its saved state.
                    # No neural operation is dispatched in this recovery.
                    if any(vars(dispatch)[name] not in (prior, True)
                            for (_field, _prefix, prior), (_other, name) in zip(self.flags, _FLAGS)):
                        raise RuntimeError("Ultra rollback observed a foreign global mode transition")
                    self._flags_ready()
                    if baseline: _DPUSH(self.mode)
                    _DEXIT(self.mode, None, None, None)
            if not _same(tuple((_FSTACK if self.function else _DSTACK)()), self.stack):
                raise RuntimeError("Ultra mode rollback did not restore its exact original TLS stack")
            if self.flags and any(tuple(getattr(self.mode, field)) != prefix or vars(dispatch)[global_name] is not prior
                    for (field, prefix, prior), (_field, global_name) in zip(self.flags, _FLAGS)):
                raise RuntimeError("Ultra mode rollback did not restore its stock saved-flag boundary")
            self.done = True


class AutogradLease:
    """Keep the context object BEFORE its stock constructor mutates TLS."""
    def __init__(self):
        require_runtime()
        self.thread, self.previous = threading.get_ident(), _GREAD()
        self.context = object.__new__(_GRAD)
        self.context.prev, self.context.mode = self.previous, False
        self.done, self.attempted = False, False

    def enter(self):
        with LOCK:
            require_runtime()
            if threading.get_ident() != self.thread: raise RuntimeError("Ultra autograd TLS crossed its original thread")
            self.done, self.attempted = False, True
            _GINIT(self.context, False)
            _GENTER(self.context)
            # Resuming an external callback preserves the OUTER restore
            # value, not a callback-local threading preference.
            self.context.prev = self.previous

    def close(self):
        with LOCK:
            if self.done: return
            require_runtime()
            if threading.get_ident() != self.thread: raise RuntimeError("Ultra autograd cleanup crossed its original thread")
            if self.attempted:
                self.context.prev = self.previous
                _GEXIT(self.context, None, None, None)
            if _GREAD() is not self.previous:
                raise RuntimeError("Ultra autograd cleanup did not restore its exact prior TLS setting")
            self.done = True


from .exact_prefix_reuse import register_native_pure_helpers as _register_activity_lifecycle
_register_activity_lifecycle(globals())
