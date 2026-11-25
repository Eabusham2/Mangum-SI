"""Closed plain Basic sparse-router DATA, never a live birth/update grant.

An allocated tile is physically 64x64, even at a current population edge.
Dormant cells are canonical zero and remain excluded from reads/updates. This
small explicitly accounted padding preserves old packed row geometry when a
population grows; no possible NxN matrix or per-contact control is allocated.
"""
from __future__ import annotations

import math
import re
import struct
from typing import NamedTuple

from .basic_ternary_codec import iter_pack_scales
from .basic_ternary_layout import BasicOwnerLayout,MAX_SAFE_INTEGER


ROUTER_BLOCK=64
ROUTER_SCALE=1.0
ROUTER_MATH="basic-plain-lif-stochastic-stdp-next-tick-v1"
ROUTER_COVERAGE=("plain-sparse-zero-recurrence","lif-and-per-neuron-traces",
    "next-tick-stdp-canonical-rng-publication","two-plain-projections")
_BLOCK=re.compile(r"r(0|[1-9][0-9]*)_c(0|[1-9][0-9]*)\Z")


class BasicRouterDeclaration(NamedTuple):
    module_name:str
    idea_dim:int
    neurons:int
    leak:float=.88
    threshold:float=.55
    learning_rate:float=.035
    tau_pre:float=8.
    tau_post:float=8.
    a_plus:float=1.
    a_minus:float=1.05


class BasicRouterOwnerRecipe(NamedTuple):
    qualified_name:str
    layout:BasicOwnerLayout
    shared_scale:float
    weight_initial_level:int|None
    bias_initial_level:int|None


def validate_router_declaration(value):
    if(type(value)is not BasicRouterDeclaration or type(value.module_name)is not str or not value.module_name
            or len(value.module_name)>430
            or any(not part or not(part.isidentifier()or part.isdecimal())for part in value.module_name.split("."))
            or any(type(n)is not int or not 1<=n<=MAX_SAFE_INTEGER for n in(value.idea_dim,value.neurons))):
        raise ValueError("Basic router needs its exact qualified idea/population declaration")
    for name in("leak","threshold","learning_rate","tau_pre","tau_post","a_plus","a_minus"):
        number=getattr(value,name)
        if type(number)not in(int,float)or not math.isfinite(number):
            raise ValueError("Basic router coefficients need exact finite numbers, not flags")
    if not 0<=value.leak<1 or value.threshold<=0 or min(value.learning_rate,value.a_plus,value.a_minus)<0:
        raise ValueError("Basic router has invalid LIF/STDP coefficients")
    # Existing ordinary STDP normalizes tau with max(tau,1e-3); preserve it.
    if value.neurons>(MAX_SAFE_INTEGER-65536)//64:
        raise ValueError("Basic router per-neuron activity framing exceeds exact byte arithmetic")
    return value


def router_projection_recipes(value):
    validate_router_declaration(value)
    raw=b"".join(iter_pack_scales((math.sqrt(3./(value.idea_dim+value.neurons)),),1,chunk_bytes=2))
    scale=struct.unpack("<e",raw)[0]
    return(BasicRouterOwnerRecipe(value.module_name+".input_projection",BasicOwnerLayout(value.neurons,value.idea_dim,True),scale,None,0),
        BasicRouterOwnerRecipe(value.module_name+".output_projection",BasicOwnerLayout(value.idea_dim,value.neurons,True),scale,None,0))


def router_block_key(row,column):
    if any(type(n)is not int or not 0<=n<=MAX_SAFE_INTEGER for n in(row,column)):
        raise ValueError("Basic sparse block coordinates must be exact nonnegative integers")
    return "r%d_c%d"%(row,column)


def router_block_address(value,key):
    validate_router_declaration(value)
    if type(key)is not str or len(key)>64:raise ValueError("Basic sparse block key is malformed")
    match=_BLOCK.fullmatch(key)
    if match is None:raise ValueError("Basic sparse keys have no parallel layer/alias syntax")
    row,column=int(match[1]),int(match[2]);limit=(value.neurons+ROUTER_BLOCK-1)//ROUTER_BLOCK
    if row>=limit or column>=limit:raise ValueError("Basic sparse block exceeds the actual population")
    start_row,start_column=row*ROUTER_BLOCK,column*ROUTER_BLOCK
    return(row,column,start_row,start_column,min(ROUTER_BLOCK,value.neurons-start_row),min(ROUTER_BLOCK,value.neurons-start_column))


def router_block_recipe(value,key):
    router_block_address(value,key)
    return BasicRouterOwnerRecipe(value.module_name+".synapses.blocks."+key,
        BasicOwnerLayout(ROUTER_BLOCK,ROUTER_BLOCK,False),ROUTER_SCALE,0,None)


def router_activity_specs(value,region_count=1):
    validate_router_declaration(value)
    if type(region_count)is not int or not 1<=region_count<=value.neurons:
        raise ValueError("Basic router region frontier has another exact extent")
    n=value.neurons
    return(("population.membrane","F32",(n,)),("population.spike_count","F32",(n,)),
        ("synapses.pre_trace","F32",(n,)),("synapses.post_trace","F32",(n,)),
        ("synapses.plasticity_events","I64",()),("synapses.decay_cycles","I64",()),
        ("active_prefix_neurons","I64",()),("region_ends","I64",(region_count,)))


def router_view_record(value,allocated_keys=()):
    validate_router_declaration(value)
    if type(allocated_keys)is not tuple:raise ValueError("Basic router DATA keys need an immutable ordered closure")
    addresses=tuple(router_block_address(value,key)[:2]for key in allocated_keys)
    if addresses!=tuple(sorted(set(addresses))):raise ValueError("Basic router DATA has duplicate/out-of-order topology")
    return{"kind":"plain-sparse-router","modulePath":value.module_name,"ideaDim":value.idea_dim,
        "neurons":value.neurons,"leak":value.leak,"threshold":value.threshold,"learningRate":value.learning_rate,
        "tauPre":value.tau_pre,"tauPost":value.tau_post,"aPlus":value.a_plus,"aMinus":value.a_minus,
        "tileSize":ROUTER_BLOCK,"sharedScale":ROUTER_SCALE,"dormant":"exact-zero",
        "math":ROUTER_MATH,"blocks":list(allocated_keys)}


def parse_router_view(value):
    fields={"kind","modulePath","ideaDim","neurons","leak","threshold","learningRate","tauPre","tauPost",
        "aPlus","aMinus","tileSize","sharedScale","dormant","math","blocks"}
    if(type(value)is not dict or set(value)!=fields or value["kind"]!="plain-sparse-router"
            or type(value["tileSize"])is not int or value["tileSize"]!=ROUTER_BLOCK
            or type(value["sharedScale"])not in(int,float)or value["sharedScale"]!=ROUTER_SCALE
            or value["dormant"]!="exact-zero"or value["math"]!=ROUTER_MATH or type(value["blocks"])is not list):
        raise ValueError("Basic sparse router has another closed DATA schema")
    result=BasicRouterDeclaration(value["modulePath"],value["ideaDim"],value["neurons"],value["leak"],value["threshold"],
        value["learningRate"],value["tauPre"],value["tauPost"],value["aPlus"],value["aMinus"])
    keys=tuple(value["blocks"]);router_view_record(result,keys)
    return result,keys


__all__=["BasicRouterDeclaration","BasicRouterOwnerRecipe","ROUTER_BLOCK","ROUTER_SCALE","ROUTER_MATH",
    "ROUTER_COVERAGE","validate_router_declaration","router_projection_recipes","router_block_key",
    "router_block_address","router_block_recipe","router_activity_specs","router_view_record","parse_router_view"]
