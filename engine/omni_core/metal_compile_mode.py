"""Owned-worker provenance for the first public Metal shader compilation.

Import and installation are metadata-only. Nothing compiles, probes a device,
changes an environment flag or constructs neural state. The normal compile
entry remains the delegate and retains its public signature/return/errors.

PyTorch 2.10 captures PYTORCH_MPS_FAST_MATH once in compileLibrary. An owned
early bootstrap can witness that first successful public compilation. Direct
or unknown/replaced compiler contexts cannot claim this provenance.
"""
from __future__ import annotations

import functools
import os
import threading
import types

_STATE_ATTRIBUTE = "_omni_owned_metal_compile_witness_v1"
_INSTALL_LOCK_ATTRIBUTE = "_omni_owned_metal_compile_install_lock_v1"
_TORCH_GIT_REVISION = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"


def _torch_module(value):
    if value is None:
        import torch
        return torch
    return value


def _runtime(torch):
    return str(getattr(torch, "__version__", "")), str(getattr(getattr(torch, "version", None), "git_version", ""))


def _fast_flag():
    # Exactly the 2.10 native rule: even an explicitly empty value is Fast.
    value = os.environ.get("PYTORCH_MPS_FAST_MATH")
    return value is not None and value != "0"


def _known_actual_compile(torch, function):
    version, git = _runtime(torch)
    return (version.split("+")[0] == "2.10.0" and git == _TORCH_GIT_REVISION
        and type(function) is types.FunctionType and function.__module__ == "torch.mps"
        and function.__name__ == "compile_shader" and function.__code__.co_argcount == 1
        and function.__code__.co_kwonlyargcount == 0 and function.__code__.co_flags & 12 == 0
        and function.__globals__.get("torch") is torch
        and function.__code__.co_filename.replace("\\", "/").endswith("torch/mps/__init__.py")
        and {"_mps_compileShader", "_embed_headers"}.issubset(function.__code__.co_names))


class _CompileWitness:
    def __init__(self, torch, owner, original):
        self.torch, self.owner, self.original = torch, owner, original
        self.original_code, self.runtime = original.__code__, _runtime(torch)
        self.wrapper = self.wrapper_code = None
        self.lock = threading.RLock()
        self.phase, self.fast, self.ambiguous = "awaiting", None, False


def _state(torch):
    owner = getattr(torch, "mps", None)
    current = getattr(owner, "compile_shader", None)
    if type(current) is not types.FunctionType: return None
    state = current.__dict__.get(_STATE_ATTRIBUTE)
    # Reference/code identity, not a JSON marker or class-name assertion. The
    # references live on the actual compile entry, so package aliases share
    # the same state rather than recreating/resetting a first-call witness.
    try:
        if (state is None or state.torch is not torch or state.owner is not owner
                or state.wrapper is not current or state.wrapper_code is not current.__code__
                or current.__wrapped__ is not state.original
                or state.original.__code__ is not state.original_code
                or state.original.__dict__.get(_STATE_ATTRIBUTE) is not state
                or state.runtime != _runtime(torch) or not _known_actual_compile(torch, state.original)):
            return None
    except (AttributeError, TypeError):
        return None
    return state


def install_owned_metal_compile_recorder(torch_module=None, *, worker_role="neural"):
    """Install only at an owned early neural-worker bootstrap.

    Caller custody is a code/bootstrap contract, not a renderer/model setting.
    Installation cannot infer past compilation in an embedding application.
    Inspection/catalog roles do not mutate the public compile entry.
    """
    if str(worker_role).strip().lower() != "neural": return False
    torch = _torch_module(torch_module)
    owner = getattr(torch, "mps", None)
    if owner is None: return False
    # dict.setdefault is process-atomic under Python's GIL, including aliases
    # that loaded this stdlib-only file under different module names.
    lock = owner.__dict__.setdefault(_INSTALL_LOCK_ATTRIBUTE, threading.RLock())
    with lock:
        if _state(torch) is not None: return True
        original = getattr(owner, "compile_shader", None)
        if not _known_actual_compile(torch, original): return False
        if original.__dict__.get(_STATE_ATTRIBUTE) is not None:
            return False  # A replaced/detached recorder is not a fresh origin.
        witness = _CompileWitness(torch, owner, original)

        @functools.wraps(original)
        def compile_shader(source):
            mode = _fast_flag()
            with witness.lock:
                first = witness.phase == "awaiting"
                if first:
                    witness.phase, witness.fast = "compiling", mode
                elif witness.phase == "compiling" and mode != witness.fast:
                    witness.ambiguous = True
            try:
                result = original(source)
            except BaseException:
                if first:
                    with witness.lock: witness.phase = "unknown"
                raise  # Original compiler/preprocessing/cleanup failure intact.
            if first:
                with witness.lock:
                    witness.phase = ("unknown" if witness.ambiguous or _fast_flag() != mode
                        else "fast" if mode else "safe")
            return result

        witness.wrapper, witness.wrapper_code = compile_shader, compile_shader.__code__
        compile_shader.__dict__[_STATE_ATTRIBUTE] = witness
        original.__dict__[_STATE_ATTRIBUTE] = witness
        owner.compile_shader = compile_shader
        return True


def witnessed_safe_metal_compile(torch_module=None):
    """True only for this live, unchanged, successfully witnessed Safe entry."""
    torch = _torch_module(torch_module)
    state = _state(torch)
    if state is None: return False
    with state.lock:
        return state.phase == "safe" and not _fast_flag()


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
    _register_direct_native_helpers(globals())
else:
    # Immutable native definition witnesses; not observations or allocation authority.
    from types import FunctionType as _DirectFunction
    _direct_symbols = tuple((name, value) for name, value in tuple(globals().items())
        if not name.startswith(("_DIRECT_ACTIVITY", "_register_direct", "_direct_"))
        and (type(value) is _DirectFunction and getattr(value, "__module__", "").startswith(__package__ or __name__)
            or isinstance(value, type) and getattr(value, "__module__", None) == __name__
            or type(value).__module__ == "functools" and hasattr(value, "__wrapped__")
                and getattr(value, "__module__", None) == __name__))
    _direct_members = tuple((owner, name, value) for _field, owner in _direct_symbols if isinstance(owner, type)
        for name, value in tuple(vars(owner).items())
        if type(value) is _DirectFunction or isinstance(value, (property, staticmethod, classmethod)))
    _direct_attributes = tuple((owner, name, vars(owner).get(name))
        for _field, owner in _direct_symbols if isinstance(owner, type)
        for name in ("__init__", "__new__", "__getattribute__", "__getattr__", "__dict__"))
    _direct_functions = []
    for _field, _value in _direct_symbols:
        if not isinstance(_value, type): _direct_functions.append(_value)
    for _owner, _field, _value in _direct_members:
        if isinstance(_value, (staticmethod, classmethod)): _direct_functions.append(_value.__func__)
        elif type(_value) is property: _direct_functions.extend(value for value in (_value.fget, _value.fset, _value.fdel) if value is not None)
        else: _direct_functions.append(_value)
    for _function in tuple(_direct_functions):
        _wrapped = getattr(_function, "__wrapped__", None)
        if _wrapped is not None: _direct_functions.append(_wrapped)
        _direct_functions.extend(value for value in (*(getattr(_function, "__defaults__", None) or ()),
            *(getattr(_function, "__kwdefaults__", None) or {}).values())
            if type(value) is _DirectFunction)
    _DIRECT_ACTIVITY_DEFINITIONS = (_direct_symbols, _direct_members, _direct_attributes, tuple(
        (function, getattr(function, "__code__", None), getattr(function, "__defaults__", None),
         getattr(function, "__kwdefaults__", None),
         tuple((key, id(value)) for key, value in (getattr(function, "__kwdefaults__", None) or {}).items()),
         tuple((cell, id(cell.cell_contents)) for cell in getattr(function, "__closure__", None) or ()),
         getattr(function, "__wrapped__", None)) for function in _direct_functions))
    del _direct_symbols, _direct_members, _direct_attributes, _direct_functions
