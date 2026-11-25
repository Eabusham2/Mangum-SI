"""Exact CfC composite DATA: plain packed projections, no live authority."""
from __future__ import annotations

import math
import struct
from typing import NamedTuple

from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER
from .basic_ternary_codec import iter_pack_scales


CFC_COVERAGE = ("closed-form-continuous-cell", "input-and-state-adjoint", "three-plain-projections")
CFC_MATH = "cfc-f32-analytic-interpolation-v1"
CFC_ROLES = ("candidate", "gate", "time_constant")


class BasicCfCDeclaration(NamedTuple):
    module_name: str
    input_size: int
    hidden_size: int


def cfc_owner_declarations(value):
    if (type(value) is not BasicCfCDeclaration or type(value.module_name) is not str or not value.module_name
            or len(value.module_name) > 470 or any(not p or not(p.isidentifier() or p.isdecimal()) for p in value.module_name.split("."))
            or any(type(v) is not int or not 1 <= v <= MAX_SAFE_INTEGER for v in (value.input_size,value.hidden_size))
            or value.input_size + value.hidden_size > MAX_SAFE_INTEGER):
        raise ValueError("Basic CfC needs its exact qualified input/hidden declaration")
    width = value.input_size + value.hidden_size
    layout = BasicOwnerLayout(value.hidden_size, width, True)
    raw = b"".join(iter_pack_scales((math.sqrt(3. / (width + value.hidden_size)),), 1, chunk_bytes=2))
    scale = struct.unpack("<e", raw)[0]
    return tuple((value.module_name + "." + role, layout, scale) for role in CFC_ROLES)


def cfc_view_record(value):
    cfc_owner_declarations(value)
    return {"kind":"cfc","modulePath":value.module_name,"inputSize":value.input_size,
        "hiddenSize":value.hidden_size,"owners":[value.module_name+"."+role for role in CFC_ROLES],"math":CFC_MATH}


def parse_cfc_view(value):
    if (type(value) is not dict or set(value)!={"kind","modulePath","inputSize","hiddenSize","owners","math"}
            or value["kind"]!="cfc" or value["math"]!=CFC_MATH):
        raise ValueError("Basic CfC has another exact closed DATA schema")
    result=BasicCfCDeclaration(value["modulePath"],value["inputSize"],value["hiddenSize"])
    cfc_owner_declarations(result)
    if type(value["owners"]) is not list or value["owners"]!=cfc_view_record(result)["owners"]:
        raise ValueError("Basic CfC DATA changed its three actual projection roles")
    return result
