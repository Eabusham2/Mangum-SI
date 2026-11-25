"""Exact measurement scope for supported runtime device report interfaces.

Optional Torch runtimes expose their process allocator, not a whole-device
driver process table. Keep that distinction throughout the existing custody
and ninety-percent admission path instead of upgrading a counter's meaning.
"""
from __future__ import annotations

import re


def device_usage_source_kind(execution_device):
    if execution_device == "mps" or isinstance(execution_device, str) and re.fullmatch(r"cuda:[0-9]+", execution_device):
        return "process-driver"
    if isinstance(execution_device, str) and re.fullmatch(r"(?:xpu|npu|tpu|lpu):[0-9]+", execution_device):
        return "process-allocator"
    raise ValueError("device usage has no implemented driver/allocator measurement scope")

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

