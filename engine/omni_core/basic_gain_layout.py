"""Closed scalar/RMS composite DATA, never a live owner/capability."""
from __future__ import annotations

import math
import struct
from typing import NamedTuple

from .basic_table_layout import BasicTableDeclaration, validate_table_declaration


GAIN_MATH = "basic-cpu-f64-statistics-f32-output-v1"
GAIN_COVERAGE = ("rms-identity-plus-plain-offset", "tanh-base-plus-plain-digits",
    "unchanged-forward-input-adjoint", "flat128-gain-derivatives")


class BasicRmsDeclaration(NamedTuple):
    module_name: str
    dimensions: int
    eps: float = 1e-6


class BasicScalarDeclaration(NamedTuple):
    module_name: str
    base: float
    digits: int = 16
    digit_scale: float = 0.025


def _finite(value, label, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or positive and value <= 0:
        raise ValueError("Basic " + label + " requires its finite fixed scalar")
    return float(value)


def gain_leaf(value):
    if type(value) is BasicRmsDeclaration:
        _finite(value.eps, "RMS epsilon", positive=True)
        leaf = BasicTableDeclaration(value.module_name + ".scale_delta", "embedding", 1, value.dimensions,
            0.125, initial_level=0)
    elif type(value) is BasicScalarDeclaration:
        _finite(value.base, "residual base")
        leaf = BasicTableDeclaration(value.module_name + ".levels", "embedding", 1, value.digits,
            value.digit_scale, initial_level=0)
    else: raise TypeError("Basic scalar/RMS needs its exact closed immutable declaration type")
    _owner, _layout, encoded = validate_table_declaration(leaf)
    # Keep ORIGINAL scalar constructor digit_scale in its own closed record,
    # but derive the canonical leaf declaration from actual FP16 bytes. MSS
    # restores those same bytes, not the pre-rounding Python literal0.025.
    return leaf._replace(shared_scale=struct.unpack("<e", encoded)[0])


def gain_view_record(value):
    leaf = gain_leaf(value)
    return ({"kind": "rms-norm", "modulePath": value.module_name, "leafPath": leaf.module_name,
        "dimensions": value.dimensions, "eps": float(value.eps), "math": GAIN_MATH}
        if type(value) is BasicRmsDeclaration else
        {"kind": "residual-scalar", "modulePath": value.module_name, "leafPath": leaf.module_name,
        "digits": value.digits, "base": float(value.base), "digitScale": value.digit_scale, "math": GAIN_MATH})


def parse_gain_view(value):
    if type(value) is not dict: raise ValueError("Basic v4 composite has another closed DATA map")
    if value.get("kind") == "rms-norm" and set(value) == {"kind", "modulePath", "leafPath", "dimensions", "eps", "math"}:
        result = BasicRmsDeclaration(value["modulePath"], value["dimensions"], value["eps"])
    elif value.get("kind") == "residual-scalar" and set(value) == {"kind", "modulePath", "leafPath", "digits", "base", "digitScale", "math"}:
        result = BasicScalarDeclaration(value["modulePath"], value["base"], value["digits"], value["digitScale"])
    else: raise ValueError("Basic v4 composite has another exact role/control schema")
    if value["math"] != GAIN_MATH or gain_leaf(result).module_name != value["leafPath"]:
        raise ValueError("Basic v4 composite changed its fixed math convention/child path")
    return result


__all__ = ["BasicRmsDeclaration", "BasicScalarDeclaration", "GAIN_MATH", "GAIN_COVERAGE", "gain_leaf",
    "gain_view_record", "parse_gain_view"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
