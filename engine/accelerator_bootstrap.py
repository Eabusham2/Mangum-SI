"""Explicit optional Torch SDK activation before neural runtime imports.

Default startup leaves Torch's normal backend autoload unchanged. PrivateUse1
SDKs are never guessed/imported together, and missing optional SDKs do not
discard saved state or stop the CPU worker.
"""
from __future__ import annotations

import importlib
import os
import sys
from contextlib import redirect_stdout


_STATUS = {"requestedBackend": None, "module": None, "activated": False, "warnings": []}


def configure_accelerator_backend(*, environment=None, importer=importlib.import_module):
    global _STATUS
    settings = os.environ if environment is None else environment
    selected = settings.get("OMNI_TORCH_ACCELERATOR_BACKEND", "").strip().lower()
    # This must precede even Torch's normal vendor-backend autoload. Other
    # backends ignore it; an explicit override keeps native NPU unqualified.
    os.environ["TORCH_NPU_FALLBACK_CPU_DISABLE"] = settings.get(
        "TORCH_NPU_FALLBACK_CPU_DISABLE", os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE", "1"))
    status = {"requestedBackend": selected or None, "module": None, "activated": False, "warnings": []}
    if not selected:
        _STATUS = status
        return dict(status)
    if selected not in {"npu", "tpu", "lpu", "xpu", "rocm", "graphnpu"}:
        status["warnings"].append("Unknown optional accelerator backend; normal Torch discovery remains available.")
    elif selected == "graphnpu":
        # Graph runtimes are inspected and qualified separately on a
        # measured device; no eager vendor import or guessed CPU fallback.
        pass
    elif selected == "lpu":
        status["warnings"].append("LPU support uses the selected vendor's registered Torch tensor runtime. No universal LPU SDK is assumed or auto-imported; native packed arithmetic must qualify separately.")
    else:
        name = {"npu": "torch_npu", "tpu": "torch_tpu", "xpu": "torch", "rocm": "torch"}[selected]
        status["module"] = name
        previous_autoload = os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        try:
            with redirect_stdout(sys.stderr):
                backend = importer(name)
            if selected == "rocm" and not getattr(getattr(backend, "version", None), "hip", None):
                raise RuntimeError("Torch has no HIP backend")
            status["activated"] = True
        except (ImportError, RuntimeError, OSError, ValueError) as error:
            status["warnings"].append("Optional %s SDK activation was unavailable (%s). Use a compatible installed Torch runtime; existing CPU operation and saved brains remain unchanged." % (selected.upper(), type(error).__name__))
        finally:
            if previous_autoload is None:
                os.environ.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
            else:
                os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = previous_autoload
    _STATUS = status
    return {**status, "warnings": list(status["warnings"])}


def accelerator_bootstrap_warnings():
    return list(_STATUS["warnings"])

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

