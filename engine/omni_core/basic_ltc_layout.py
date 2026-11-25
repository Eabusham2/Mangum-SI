"""Closed Basic LTC DATA/owner recipes; no live factory/source authority.

The CURRENT ordinary cell initializes leak with trit-1 at scale.25 and unit
strength, hence physical logit-.25 (NOT-1). Capacitance starts at0. Basic keeps
those direct ternary alphabets, not a permanent extra baseline offset. Only
the ordinary softplus floors +.05/+ .25 are fixed physical offsets.
"""
from __future__ import annotations

import math
import struct
from typing import NamedTuple

from .basic_ternary_codec import iter_pack_scales
from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER


LTC_MATH = "basic-ltc-direct-ternary-f32-euler-tanh-v1"
LTC_COVERAGE = ("actual-ltc-five-owner-component", "bounded128-physical-coefficients",
    "ordinary-euler-tanh-recurrence", "unchanged-forward-activity-adjoints", "flat128-ltc-derivatives")
LTC_CHILDREN = ("conductance", "reversal", "input_drive", "leak_logit", "capacitance_logit")
LTC_COEFFICIENT_SCALE = .25
LTC_LEAK_FLOOR, LTC_CAPACITANCE_FLOOR = .05, .25
LTC_PHYSICAL_TILE = 128


class BasicLtcDeclaration(NamedTuple):
    module_name: str
    input_size: int
    hidden_size: int
    solver_steps: int = 3


class BasicLtcOwnerRecipe(NamedTuple):
    qualified_name: str
    layout: BasicOwnerLayout
    shared_scale: float
    weight_initial_level: int | None
    bias_initial_level: int | None


def _integer(value, label, minimum=1):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic LTC " + label + " needs its exact safe integer")
    return value


def _name(value):
    if (type(value) is not str or not value or len(value) > 480
            or any(not part or not (part.isidentifier() or part.isdecimal()) for part in value.split("."))):
        raise ValueError("Basic LTC needs its exact qualified module path")
    return value


def _scale(value):
    return struct.unpack("<e", b"".join(iter_pack_scales((value,), 1, chunk_bytes=2)))[0]


def ltc_owner_recipes(value):
    if type(value) is not BasicLtcDeclaration:
        raise TypeError("Basic LTC requires its exact immutable DATA declaration")
    _name(value.module_name)
    incoming = _integer(value.input_size, "input size")
    hidden = _integer(value.hidden_size, "hidden size")
    _integer(value.solver_steps, "solver steps")
    joined = _integer(incoming + hidden, "joined width")
    result = []
    for name, width, bias, scale, level in (
            ("conductance", joined, True, math.sqrt(3. / (joined + hidden)), None),
            ("reversal", joined, True, math.sqrt(3. / (joined + hidden)), None),
            ("input_drive", incoming, True, math.sqrt(3. / (incoming + hidden)), None),
            ("leak_logit", 1, False, LTC_COEFFICIENT_SCALE, -1),
            ("capacitance_logit", 1, False, LTC_COEFFICIENT_SCALE, 0)):
        result.append(BasicLtcOwnerRecipe(value.module_name + "." + name, BasicOwnerLayout(hidden, width, bias),
            _scale(scale), level, 0 if bias else None))
    return tuple(result)


def ltc_declaration_from_constructor(module_name, arguments, keywords):
    if type(arguments) is not tuple or len(arguments) > 3 or type(keywords) is not dict:
        raise TypeError("Basic LTC has another exact ordinary constructor signature")
    fields = ("input_size", "hidden_size", "solver_steps")
    values = dict(zip(fields, arguments))
    for name, item in keywords.items():
        if name not in fields or name in values:
            raise TypeError("Basic LTC has unknown or duplicate constructor fields")
        values[name] = item
    if not {"input_size", "hidden_size"} <= set(values):
        raise TypeError("Basic LTC is missing its actual input/hidden dimensions")
    raw_steps = values.get("solver_steps", 3)
    if type(raw_steps) not in (int, float) or not math.isfinite(raw_steps):
        raise ValueError("Basic LTC solver steps need finite ordinary numeric configuration")
    # Preserve the ordinary ctor's max(1,int(...)) normalization ONCE. Saved
    # DATA always records the resulting exact positive integer, never a flag.
    values["solver_steps"] = max(1, int(raw_steps))
    result = BasicLtcDeclaration(_name(module_name), **values)
    ltc_owner_recipes(result)
    return result


def ltc_view_record(value):
    recipes = ltc_owner_recipes(value)
    return {"kind": "ltc-cell", "modulePath": value.module_name, "inputSize": value.input_size,
        "hiddenSize": value.hidden_size, "solverSteps": value.solver_steps,
        "ownerPaths": [recipe.qualified_name for recipe in recipes], "math": LTC_MATH}


def parse_ltc_view(value):
    fields = {"kind", "modulePath", "inputSize", "hiddenSize", "solverSteps", "ownerPaths", "math"}
    if (type(value) is not dict or set(value) != fields or type(value["kind"]) is not str or value["kind"] != "ltc-cell"
            or type(value["math"]) is not str or value["math"] != LTC_MATH
            or type(value["ownerPaths"]) is not list or any(type(name) is not str for name in value["ownerPaths"])):
        raise ValueError("Basic LTC has another closed role/math/owner DATA schema")
    result = BasicLtcDeclaration(value["modulePath"], value["inputSize"], value["hiddenSize"], value["solverSteps"])
    expected = ltc_view_record(result)
    if value != expected:
        raise ValueError("Basic LTC DATA changed its exact ordinary geometry/owner closure")
    return result


__all__ = ["BasicLtcDeclaration", "BasicLtcOwnerRecipe", "LTC_MATH", "LTC_COVERAGE", "LTC_CHILDREN",
    "LTC_COEFFICIENT_SCALE", "LTC_LEAK_FLOOR", "LTC_CAPACITANCE_FLOOR", "LTC_PHYSICAL_TILE",
    "ltc_owner_recipes", "ltc_declaration_from_constructor", "ltc_view_record", "parse_ltc_view"]
