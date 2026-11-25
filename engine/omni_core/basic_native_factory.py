"""Actual privately owned Basic MATRIX COMPONENT birth/restore foundation.

This deliberately cannot adopt/publish a whole brain. Embedding/convolution/
other projection views, the complete brain factory, private training namespace
and training/RNG-root fate are still mandatory separate integrations. A saved
coverage flag cannot manufacture them. No process-global RNG is read or set.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import inspect
from itertools import repeat
import math
from pathlib import Path
import struct
import threading
from typing import NamedTuple
import uuid
import weakref

import torch

from .basic_packed_owner import BasicPackedOwner, BasicOwnerCleanupPending, BasicSourceIntegrityError, _safe_bytes
from .basic_ternary_layout import BasicOwnerLayout
from .basic_ternary_codec import iter_pack_scales, iter_pack_shared_scale, iter_pack_trits
from .native_core_paging import NativeCorePager, current_native_core_pager
from .offload import ResourcePolicy


COVERAGE = ("matrix-forward", "matrix-input-adjoint")
_KEY, _RESTORE_KEY = object(), object()
_DOMAINS, _SOURCES, _DEFERRED, _CUSTODY = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet(), set()
_GENERATORS = weakref.WeakKeyDictionary()
_OWNER_DOMAINS = weakref.WeakKeyDictionary()
_COMPONENT_ORIGINS = weakref.WeakKeyDictionary()
_BIRTH = ContextVar("omni_actual_basic_component_birth", default=None)
_LINEAR_BIRTH = ContextVar("omni_actual_basic_native_linear_birth", default=None)
_LINEAR_BACKENDS = weakref.WeakSet()
_TABLE_BIRTH = ContextVar("omni_actual_basic_native_table_birth", default=None)
_TABLE_BACKENDS = weakref.WeakSet()
_GAIN_BIRTH = ContextVar("omni_actual_basic_native_gain_birth", default=None)
_GAIN_BACKENDS = weakref.WeakSet()
_CONV_BIRTH = ContextVar("omni_actual_basic_native_convolution_birth", default=None)
_CONV_BACKENDS = weakref.WeakSet()
_CONV_STAMPS, _CONV_PENDING = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_CONV_RETURNS, _CONV_VIEW_ISSUED = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_CFC_BIRTH=ContextVar("omni_actual_basic_cfc_birth",default=None)
_CFC_BACKENDS=weakref.WeakSet()
_CFC_PENDING,_CFC_ISSUED=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_CFC_ACTIVITY_ORIGINS=weakref.WeakKeyDictionary()
_ROUTER_BIRTH=ContextVar("omni_actual_basic_router_birth",default=None)
_ROUTER_BACKENDS=weakref.WeakSet()
_ROUTER_PENDING=weakref.WeakKeyDictionary()
_ROUTER_ACTIVITIES=weakref.WeakKeyDictionary()
_BRAIN_PLANS=weakref.WeakKeyDictionary()
_BRAIN_BINDINGS=weakref.WeakKeyDictionary()
_BRAIN_CLOSE_CUSTODY={}
_BRAIN_DOMAIN_CLOSED=weakref.WeakSet()
_BRAIN_CLOSED=weakref.WeakSet()
_BRAIN_HOST_RECOVERY=weakref.WeakKeyDictionary()
_GROWTH_RETURNS=weakref.WeakKeyDictionary()
_LTC_BIRTH = ContextVar("omni_actual_basic_ltc_birth", default=None)
_LTC_BACKENDS = weakref.WeakSet()
_LTC_PENDING, _LTC_ISSUED, _LTC_ACTIVITY_ORIGINS = (weakref.WeakKeyDictionary() for _ in range(3))
CONVOLUTION_COVERAGE = ("plain-grouped-convolution", "plain-transposed-convolution", "numeric-zero-padding",
    "unchanged-two-owner-input-adjoint", "flat128-weight-bias-derivatives")


class BasicMatrixDeclaration(NamedTuple):
    qualified_name: str
    layout: BasicOwnerLayout
    shared_scale: float


def _router_declarations(values):
    from .basic_router_layout import router_projection_recipes
    if type(values)is not tuple or not values:raise ValueError("plain router needs immutable exact view declarations")
    names=tuple(value.module_name for value in values)
    if len(set(names))!=len(names)or any(a.startswith(b+".")for a in names for b in names if a!=b):
        raise ValueError("plain router paths cannot alias another view")
    return _declarations(tuple(BasicMatrixDeclaration(recipe.qualified_name,recipe.layout,recipe.shared_scale)
        for value in values for recipe in router_projection_recipes(value)))


class _BasicRouterConstructor:
    def __init__(self,key,domain):
        if key is not _KEY:raise TypeError("plain router constructor is actual-factory private")
        self.domain,self.thread,self.busy,self.closed=domain,threading.get_ident(),False,False
        _ROUTER_BACKENDS.add(self)
    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if self.closed or _ROUTER_BIRTH.get()is not None:raise RuntimeError("plain router constructor cannot reenter")
        token=_ROUTER_BIRTH.set(self)
        try:
            with native_projection_construction(self):yield
        finally:self.closed=True;_ROUTER_BIRTH.reset(token)
    def construct(self,*_args):raise TypeError("plain router constructor does not grant unrelated leaves")
    def construct_router(self,native_type,arguments,keywords):
        from .spiking import AssociativeSpikingRouter
        from .native_projection_construction import _FACTORY
        domain=require_basic_domain(self.domain);frame=_ROUTER_PENDING.get(domain)
        if(native_type is not AssociativeSpikingRouter or self not in _ROUTER_BACKENDS or self.closed or self.busy
                or self.thread!=threading.get_ident()or _ROUTER_BIRTH.get()is not self or _FACTORY.get()is not self
                or _BIRTH.get()is not domain or not domain._busy or domain._phase!="birthing"or frame is None):
            raise RuntimeError("plain router needs its genuine current native constructor")
        names=("idea_dim","neurons","leak","threshold","learning_rate","tau_pre","tau_post","a_plus","a_minus","metaplasticity_rate")
        if type(arguments)is not tuple or len(arguments)>len(names)or type(keywords)is not dict:raise TypeError("plain router signature changed")
        requested=dict(zip(names,arguments))
        for key,value in keywords.items():
            if key not in names or key in requested:raise TypeError("unknown/duplicate router constructor field")
            requested[key]=value
        d=frame[0]
        for name in names[:-1]:
            expected=getattr(d,name)
            if requested.get(name,expected)!=expected:raise ValueError("plain router constructor differs from original declaration")
        if requested.get("metaplasticity_rate",0)!=0:
            raise ValueError("per-contact metaplasticity is Standard/Ultra, not plain Basic")
        if any(type(requested.get(name))is not int for name in("idea_dim","neurons")):
            raise TypeError("plain router dimensions are exact required integers")
        self.busy=True
        try:
            owners=[];before=[];fences=[]
            try:
                for source in frame[1]:
                    owner=domain._construct_participant(source);owners.append(owner)
                    for previous,metadata,state,digest in before:
                        if previous._metadata()!=metadata or previous._canonical_state is not state or previous._digests()!=digest:
                            raise BasicSourceIntegrityError("earlier plain router projection changed in later birth callback")
                    from .basic_packed_owner import _Fence
                    fence=_Fence(tuple(value for _key,value in owner._canonical()));fence.enter();fences.append(fence)
                    before.append((owner,owner._metadata(),owner._canonical_state,owner._digests()))
            finally:
                for fence in reversed(fences):fence.close()
            domain._source=frame[1][0]
            from .basic_router import prepare_basic_router_birth,create_basic_router_view
            from .basic_router_activity import BasicRouterActivity
            birth=prepare_basic_router_birth(domain,d,frame[1]);frame[2].append(birth)
            BasicRouterActivity.prepare(birth)
            return create_basic_router_view(birth)
        finally:self.busy=False


def _ltc_declarations(values):
    from .basic_ltc_layout import ltc_owner_recipes
    if type(values) is not tuple or not values: raise ValueError("LTC component needs immutable actual declarations")
    recipes = tuple(ltc_owner_recipes(value) for value in values)
    names = tuple(value.module_name for value in values)
    if len(set(names)) != len(names) or any(a.startswith(b + ".") for a in names for b in names if a != b):
        raise ValueError("LTC component paths alias/contain another actual cell")
    return _declarations(tuple(BasicMatrixDeclaration(item.qualified_name, item.layout, item.shared_scale)
        for group in recipes for item in group))


class _BasicLtcConstructor:
    def __init__(self, key, domain):
        if key is not _KEY: raise TypeError("LTC constructor has no public issuer")
        self.domain, self.thread, self.busy, self.closed = domain, threading.get_ident(), False, False
        _LTC_BACKENDS.add(self)
    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if self.closed or self not in _LTC_BACKENDS or _LTC_BIRTH.get() is not None:
            raise RuntimeError("LTC constructor cannot reenter")
        token = _LTC_BIRTH.set(self)
        try:
            with native_projection_construction(self): yield
        finally: _LTC_BIRTH.reset(token); self.closed = True
    def construct(self, *_args): raise TypeError("LTC birth does not grant unrelated projection constructors")
    def construct_temporal(self, native_type, arguments, keywords):
        from .liquid import LTCCell
        from .native_projection_construction import _FACTORY
        from .basic_ltc_layout import ltc_declaration_from_constructor
        domain = require_basic_domain(self.domain); frame = _LTC_PENDING.get(domain)
        if (native_type is not LTCCell or self.closed or self.busy or self not in _LTC_BACKENDS
                or self.thread != threading.get_ident() or _LTC_BIRTH.get() is not self or _FACTORY.get() is not self
                or _BIRTH.get() is not domain or not domain._busy or domain._phase != "birthing" or frame is None):
            raise RuntimeError("LTC constructor lacks its actual lexical/domain birth")
        declaration = frame[0]
        if ltc_declaration_from_constructor(declaration.module_name, arguments, keywords) != declaration:
            raise ValueError("LTC constructor changed original dimensions/solver configuration")
        self.busy = True
        children, fences, originals = [], [], []
        try:
            from .basic_packed_owner import _Fence
            for source in frame[1]:
                child = domain._construct_participant(source); children.append(child)
                for owner, metadata, state, raw in originals:
                    if owner._metadata() != metadata or owner._canonical_state is not state or owner._digests() != raw:
                        raise BasicSourceIntegrityError("Earlier LTC owner changed in a later real birth callback")
                fence = _Fence(tuple(value for _name, value in child._canonical())); fence.enter(); fences.append(fence)
                originals.append((child, child._metadata(), child._canonical_state, child._digests()))
            domain._source = frame[1][0]
            from .basic_ltc import create_basic_ltc_view
            return create_basic_ltc_view(domain, declaration, *children)
        finally:
            for fence in reversed(fences): fence.close()
            self.busy = False


def require_basic_ltc_birth(domain, declaration, children):
    require_basic_domain(domain)._require_origin(); frame = _LTC_PENDING.get(domain)
    if (frame is None or frame[0] is not declaration or len(children) != 5 or domain in _LTC_ISSUED
            or not domain._busy or _BIRTH.get() is not domain or domain._source is not frame[1][0]
            or threading.get_ident() != domain._thread):
        raise TypeError("LTC view lacks its complete actual original factory frame")
    for source, child in zip(frame[1], children):
        if (_CONV_RETURNS.get(source) is not child or source.owner is not child or child._phase != "idle"
                or child not in domain._children or not domain._restoring and not source.complete):
            raise TypeError("LTC requires every actual initializer-return participant")
    _LTC_ISSUED[domain] = frame
    return domain


def _cfc_declarations(values):
    from .basic_liquid_layout import cfc_owner_declarations
    if type(values) is not tuple or not values:raise ValueError("CfC component needs immutable actual view declarations")
    names=[v.module_name for v in values]
    if len(set(names))!=len(names) or any(a.startswith(b+".") for a in names for b in names if a!=b):
        raise ValueError("CfC component paths alias/contain another view")
    return _declarations(tuple(BasicMatrixDeclaration(*item) for v in values for item in cfc_owner_declarations(v)))


class _BasicCfCConstructor:
    def __init__(self,key,domain):
        if key is not _KEY:raise TypeError("CfC constructor has no public issuer")
        self.domain,self.thread,self.busy,self.closed=domain,threading.get_ident(),False,False
        _CFC_BACKENDS.add(self)
    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if self.closed or self not in _CFC_BACKENDS or _CFC_BIRTH.get() is not None:raise RuntimeError("CfC constructor cannot reenter")
        token=_CFC_BIRTH.set(self)
        try:
            with native_projection_construction(self):yield
        finally:_CFC_BIRTH.reset(token);self.closed=True
    def construct(self,*_args):raise TypeError("CfC composite constructor does not grant unrelated projection births")
    def construct_temporal(self,native_type,arguments,keywords):
        from .liquid import CfCCell
        from .native_projection_construction import _FACTORY
        domain=require_basic_domain(self.domain);frame=_CFC_PENDING.get(domain)
        if (native_type is not CfCCell or self.closed or self.busy or self not in _CFC_BACKENDS
                or self.thread!=threading.get_ident() or _CFC_BIRTH.get() is not self or _FACTORY.get() is not self
                or _BIRTH.get() is not domain or not domain._busy or domain._phase!="birthing" or frame is None):
            raise RuntimeError("CfC constructor lacks its actual lexical/domain birth")
        if type(arguments) is not tuple or len(arguments)>2 or type(keywords) is not dict:raise TypeError("invalid CfC constructor signature")
        values=dict(zip(("input_size","hidden_size"),arguments))
        for key,value in keywords.items():
            if key not in("input_size","hidden_size") or key in values:raise TypeError("unknown/duplicate CfC argument")
            values[key]=value
        d=frame[0]
        if any(type(values.get(k)) is not int for k in("input_size","hidden_size")) or tuple(values[k] for k in("input_size","hidden_size"))!=(d.input_size,d.hidden_size):
            raise ValueError("CfC constructor differs from sealed original dimensions")
        self.busy=True
        try:
            children=[];fences=[];before=[]
            try:
                for source in frame[1]:
                    child=domain._construct_participant(source);children.append(child)
                    for owner,metadata,state,raw in before:
                        if owner._metadata()!=metadata or owner._canonical_state is not state or owner._digests()!=raw:
                            raise BasicSourceIntegrityError("earlier CfC projection changed in later birth callback")
                    from .basic_packed_owner import _Fence
                    fence=_Fence(tuple(v for _n,v in child._canonical()));fence.enter();fences.append(fence)
                    before.append((child,child._metadata(),child._canonical_state,child._digests()))
                domain._source=frame[1][0]
                from .basic_liquid import create_basic_cfc_view
                return create_basic_cfc_view(domain,d,*children)
            finally:
                for fence in reversed(fences):fence.close()
        finally:self.busy=False


def require_basic_cfc_birth(domain,declaration,children):
    require_basic_domain(domain)._require_origin();frame=_CFC_PENDING.get(domain)
    if (frame is None or frame[0] is not declaration or len(children)!=3 or domain in _CFC_ISSUED
            or not domain._busy or _BIRTH.get() is not domain or domain._source is not frame[1][0]
            or threading.get_ident()!=domain._thread):raise TypeError("CfC view lacks its original complete factory frame")
    for source,child in zip(frame[1],children):
        if (_CONV_RETURNS.get(source) is not child or source.owner is not child or child._phase!="idle"
                or child not in domain._children or not domain._restoring and not source.complete):
            raise TypeError("CfC view requires each actual initializer-return participant")
    _CFC_ISSUED[domain]=frame
    return domain


def _table_declarations(values):
    from .basic_table_layout import validate_table_declaration
    if type(values) is not tuple or not values:
        raise ValueError("Basic table component needs its nonempty immutable view inventory")
    owners = []
    for value in values:
        name, layout, _scale = validate_table_declaration(value)
        owners.append(BasicMatrixDeclaration(name, layout, value.shared_scale))
    normalized = _declarations(tuple(owners))
    names = tuple(value.module_name for value in values)
    if len(set(names)) != len(names) or any(a.startswith(b + ".") for a in names for b in names if a != b):
        raise ValueError("Basic table views cannot alias/contain another declared view")
    return normalized


def _gain_declarations(values):
    from .basic_gain_layout import gain_leaf
    if type(values) is not tuple or not values: raise ValueError("Basic RMS/scalar needs its immutable composite inventory")
    leaves = tuple(gain_leaf(value) for value in values)
    names = tuple(value.module_name for value in values)
    if len(set(names)) != len(names) or any(a.startswith(b + ".") for a in names for b in names if a != b):
        raise ValueError("Basic composite paths cannot alias/contain another declared composite")
    return _table_declarations(leaves), leaves


def _convolution_declarations(values):
    from .basic_convolution_layout import validate_convolution_declaration, convolution_bias_declaration
    from .basic_table_layout import validate_table_declaration
    if type(values) is not tuple or not values: raise ValueError("Basic convolution needs an immutable nonempty view inventory")
    owners, leaves, names = [], [], []
    for value in values:
        name, layout, raw = validate_convolution_declaration(value)
        owners.append(BasicMatrixDeclaration(name, layout, struct.unpack("<e", raw)[0])); names.append(value.module_name)
        bias = convolution_bias_declaration(value)
        if bias is not None:
            name, layout, raw = validate_table_declaration(bias)
            owners.append(BasicMatrixDeclaration(name, layout, struct.unpack("<e", raw)[0])); leaves.append(bias)
    if len(set(names)) != len(names) or any(a.startswith(b + ".") for a in names for b in names if a != b):
        raise ValueError("Basic convolution modules cannot alias/contain another declaration")
    return _declarations(tuple(owners)), tuple(leaves)


def _convolution_stamp(value):
    from .basic_convolution_layout import validate_convolution_declaration
    name, layout, raw = validate_convolution_declaration(value)
    return (name, layout, raw, value.module_name, value.dimensions, value.transposed, value.in_channels,
        value.out_channels, value.kernel_size, value.stride, value.padding, value.dilation, value.groups,
        value.bias, value.output_padding, value.padding_mode)


class _BasicNativeConvolutionConstructor:
    def __init__(self, key, domain):
        if key is not _KEY: raise TypeError("Basic convolution constructor has no public issuer")
        self.domain, self.thread, self.closed, self.constructing = domain, threading.get_ident(), False, False
        _CONV_BACKENDS.add(self)
    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if self not in _CONV_BACKENDS or self.closed or _CONV_BIRTH.get() is not None:
            raise RuntimeError("Basic convolution constructor cannot reenter")
        token = _CONV_BIRTH.set(self)
        try:
            with native_projection_construction(self): yield self
        finally: self.closed = True; _CONV_BIRTH.reset(token)
    def construct(self, native_type, arguments, keywords):
        from . import model as native
        from .native_projection_construction import _FACTORY
        from .basic_convolution_layout import convolution_declaration_from_constructor
        types = (native.PackedAdaptiveBitConv1d, native.PackedAdaptiveBitConv2d, native.PackedAdaptiveBitConv3d,
            native.PackedAdaptiveBitConvTranspose1d, native.PackedAdaptiveBitConvTranspose2d, native.PackedAdaptiveBitConvTranspose3d)
        domain = require_basic_domain(self.domain)
        frame = _CONV_PENDING.get(domain)
        if (self not in _CONV_BACKENDS or self.closed or self.constructing or self.thread != threading.get_ident()
                or _CONV_BIRTH.get() is not self or _FACTORY.get() is not self or _BIRTH.get() is not domain
                or domain._phase != "birthing" or not domain._busy or frame is None or domain._source is not frame[1]):
            raise RuntimeError("Basic convolution constructor lost its exact original lexical birth")
        domain._require_origin()
        if native_type not in types: raise TypeError("Basic convolution refuses an unsupported native family before initializer")
        index, declaration = types.index(native_type), frame[0]
        requested = convolution_declaration_from_constructor(declaration.module_name, index % 3 + 1, index >= 3, arguments, keywords)
        if requested != declaration: raise ValueError("Basic convolution constructor changed original geometry/controls")
        self.constructing = True
        try:
            weight = domain._construct_participant(frame[1])
            before = weight._metadata(), weight._canonical_state, weight._digests()
            from .basic_packed_owner import _Fence
            fence = _Fence(tuple(value for _name, value in weight._canonical())); fence.enter()
            try:
                bias = None
                if frame[2] is not None:
                    bias_owner = domain._construct_participant(frame[2])
                    from .basic_tables import create_basic_table_view
                    bias = create_basic_table_view(domain, _table_for_owner(domain, bias_owner.owner_id), bias_owner)
                if (weight._metadata(), weight._canonical_state, weight._digests()) != before:
                    raise BasicSourceIntegrityError("Basic earlier convolution weight changed during its real bias birth")
            finally: fence.close()
            domain._source = frame[1]
            from .basic_convolutions import create_basic_convolution_view
            return create_basic_convolution_view(domain, declaration, weight, bias)
        finally: self.constructing = False


class _BasicNativeGainConstructor:
    def __init__(self, key, domain):
        if key is not _KEY: raise TypeError("Basic gain constructor has no public issuer")
        self.domain, self.thread, self.closed, self.constructing = domain, threading.get_ident(), False, False
        _GAIN_BACKENDS.add(self)
    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if self not in _GAIN_BACKENDS or self.closed or _GAIN_BIRTH.get() is not None:
            raise RuntimeError("Basic gain constructor cannot reenter")
        token = _GAIN_BIRTH.set(self)
        try:
            with native_projection_construction(self): yield self
        finally: self.closed = True; _GAIN_BIRTH.reset(token)
    def construct(self, native_type, arguments, keywords):
        from .native_projection_construction import _FACTORY
        from .model import RMSNorm, PackedAdaptiveTernaryScalar
        from .basic_gain_layout import BasicRmsDeclaration
        domain = require_basic_domain(self.domain)
        if (self not in _GAIN_BACKENDS or self.closed or self.constructing or self.thread != threading.get_ident()
                or _GAIN_BIRTH.get() is not self or _FACTORY.get() is not self or _BIRTH.get() is not domain
                or domain._phase != "birthing" or not domain._busy):
            raise RuntimeError("Basic gain constructor lost its exact lexical birth/host owner")
        domain._require_origin()
        source = domain._source
        if type(source) is not BasicBirthSource or source not in _SOURCES:
            raise TypeError("Basic gain constructor lacks its original canonical birth source")
        declaration = _gain_for_owner(domain, source.declaration.qualified_name)
        kind = RMSNorm if type(declaration) is BasicRmsDeclaration else PackedAdaptiveTernaryScalar
        if declaration is None or native_type is not kind:
            raise TypeError("Basic gain constructor refuses this unsupported/foreign native family before initialization")
        fields = ("dimensions", "eps") if kind is RMSNorm else ("base",)
        if type(arguments) is not tuple or len(arguments) > len(fields) or type(keywords) is not dict:
            raise TypeError("Basic gain has another native constructor signature")
        values = dict(zip(fields, arguments))
        allowed = fields if kind is RMSNorm else ("base", "digits", "digit_scale")
        for name, value in keywords.items():
            if name not in allowed or name in values: raise TypeError("Basic gain has unknown/duplicate native fields")
            values[name] = value
        if kind is RMSNorm:
            if (type(values.get("dimensions")) is not int or values["dimensions"] != declaration.dimensions
                    or type(values.get("eps", 1e-6)) not in (int, float) or values.get("eps", 1e-6) != declaration.eps):
                raise ValueError("Basic RMS constructor differs from its sealed width/epsilon")
        elif (type(values.get("base")) not in (int, float) or values["base"] != declaration.base
                or type(values.get("digits", 16)) is not int or values.get("digits", 16) != declaration.digits
                or type(values.get("digit_scale", .025)) not in (int, float)
                or values.get("digit_scale", .025) != declaration.digit_scale):
            raise ValueError("Basic scalar constructor differs from its sealed base/digits/scale")
        self.constructing = True
        try:
            owner = BasicPackedOwner(source.declaration.layout, policy=domain.policy, owner_id=source.declaration.qualified_name,
                kernel_directory=domain.kernel_directory, birth_source=source)
            from .basic_tables import create_basic_table_view
            from .basic_gains import create_basic_gain_view
            leaf = create_basic_table_view(domain, _table_for_owner(domain, owner.owner_id), owner)
            return create_basic_gain_view(domain, declaration, leaf)
        finally: self.constructing = False


class _BasicNativeTableConstructor:
    """Closed actual Embedding/column-table constructors in one birth scope."""
    def __init__(self, key, domain):
        if key is not _KEY: raise TypeError("Basic table constructor has no public issuer")
        self.domain, self.thread, self.closed, self.constructing = domain, threading.get_ident(), False, False
        _TABLE_BACKENDS.add(self)

    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if self not in _TABLE_BACKENDS or self.closed or _TABLE_BIRTH.get() is not None:
            raise RuntimeError("Basic table constructor cannot reenter")
        token = _TABLE_BIRTH.set(self)
        try:
            with native_projection_construction(self): yield self
        finally: self.closed = True; _TABLE_BIRTH.reset(token)

    def _construct(self, native_type, arguments, keywords, kind):
        from .native_projection_construction import _FACTORY
        domain = require_basic_domain(self.domain)
        if (self not in _TABLE_BACKENDS or self.closed or self.constructing or self.thread != threading.get_ident()
                or _TABLE_BIRTH.get() is not self or _FACTORY.get() is not self or _BIRTH.get() is not domain
                or domain._phase != "birthing" or not domain._busy):
            raise RuntimeError("Basic table constructor lost its exact original lexical birth")
        domain._require_origin()
        source = domain._source
        if type(source) is not BasicBirthSource or source not in _SOURCES:
            raise TypeError("Basic table constructor has no actual canonical birth source")
        table = _table_for_owner(domain, source.declaration.qualified_name)
        if table is None or table.kind != kind: raise TypeError("Basic table constructor has another declared operator role")
        if type(arguments) is not tuple or len(arguments) > (3 if kind == "embedding" else 2) or type(keywords) is not dict:
            raise TypeError("Basic table constructor has another exact argument signature")
        fields = ("num_embeddings", "embedding_dim", "padding_idx") if kind == "embedding" else ("rows", "dimensions")
        values = dict(zip(fields, arguments))
        allowed = (*fields, "scale", "online_learning_rate", "initial_level") if kind == "embedding" else (*fields, "scale")
        for name, value in keywords.items():
            if name not in allowed or name in values:
                raise TypeError("Basic table constructor has unknown/duplicate fields")
            values[name] = value
        if (any(type(values.get(name)) is not int for name in fields[:2])
                or (values.get(fields[0]), values.get(fields[1])) != (table.entries, table.dimensions)):
            raise ValueError("Basic table constructor changed the exact declared dimensions")
        if kind == "embedding" and (values.get("padding_idx") != table.padding_index
                or values.get("padding_idx") is not None and type(values["padding_idx"]) is not int):
            raise ValueError("Basic table constructor changed its original fixed padding row")
        if kind != "embedding" and "padding_idx" in values: raise TypeError("column tables do not have padding semantics")
        if (values.get("online_learning_rate", 1.0) != 1.0
                or values.get("initial_level", table.initial_level) != table.initial_level):
            raise ValueError("Basic table constructor changed its original initialization/Step-owned learning semantics")
        if b"".join(iter_pack_scales((values.get("scale", table.shared_scale),), 1, chunk_bytes=2)) != source.scale:
            raise ValueError("Basic table constructor changed its original shared FP16 scale")
        self.constructing = True
        try:
            owner = BasicPackedOwner(source.declaration.layout, policy=domain.policy,
                owner_id=source.declaration.qualified_name, kernel_directory=domain.kernel_directory, birth_source=source)
            from .basic_tables import create_basic_table_view
            return create_basic_table_view(domain, table, owner)
        finally: self.constructing = False

    def construct(self, native_type, arguments, keywords):
        from .model import PackedAdaptiveTernaryEmbedding
        if native_type is not PackedAdaptiveTernaryEmbedding:
            raise TypeError("Basic table constructor refuses unsupported native operator families before initialization")
        return self._construct(native_type, arguments, keywords, "embedding")

    def construct_column_table(self, native_type, arguments, keywords):
        from .modalities import PackedTernaryTable
        if native_type is not PackedTernaryTable: raise TypeError("Basic column-table constructor has another actual native class")
        return self._construct(native_type, arguments, keywords, "column-codebook")


def _table_for_owner(domain, name):
    origin = _COMPONENT_ORIGINS.get(domain)
    if origin is not None and origin[0]=="brain-v1":return _BRAIN_PLANS[domain][2].get(name)
    if origin is None or origin[0] not in ("tables-v1", "gains-v1", "convolutions-v1"): return None
    from .basic_table_layout import validate_table_declaration
    return next((value for value in origin[3] if validate_table_declaration(value)[0] == name), None)


def _gain_for_owner(domain, name):
    origin = _COMPONENT_ORIGINS.get(domain)
    if origin is not None and origin[0]=="brain-v1":return _BRAIN_PLANS[domain][3].get(name)
    if origin is None or origin[0] != "gains-v1": return None
    from .basic_gain_layout import gain_leaf
    from .basic_table_layout import validate_table_declaration
    return next((value for value in origin[4] if validate_table_declaration(gain_leaf(value))[0] == name), None)


def require_basic_gain_birth(domain, declaration, leaf):
    from .basic_tables import require_basic_table
    original = require_basic_table(leaf, kind="embedding")
    require_basic_table_birth(domain, original[0], original[1])
    if _gain_for_owner(domain, original[7]) is not declaration:
        raise TypeError("Basic gain composite has no actual original zero-offset child issuer")
    return domain


def require_basic_convolution_birth(domain, declaration, owner, bias):
    require_basic_domain(domain)._require_origin()
    frame = _CONV_PENDING.get(domain)
    if (frame is None or frame[0] is not declaration or frame[1].owner is not owner
            or domain._source is not frame[1] or _BIRTH.get() is not domain or not domain._busy
            or domain._phase not in ("birthing", "deferred") or threading.get_ident() != domain._thread
            or owner not in domain._children):
        raise TypeError("Basic convolution view has no actual same-domain weight birth/restore issuer")
    for source in (frame[1],) if frame[2] is None else (frame[1], frame[2]):
        actual = source.owner
        if (_CONV_RETURNS.get(source) is not actual or actual is None or actual._phase != "idle"
                or domain._restoring and (type(source) is not _DeferredOwnerCustody or source not in _DEFERRED
                    or not actual._native_loading_checkpoint)
                or not domain._restoring and (type(source) is not BasicBirthSource or source not in _SOURCES
                    or not source.complete or actual._native_loading_checkpoint)):
            raise TypeError("Basic convolution view requires its actually returned complete participants")
    if domain in _CONV_VIEW_ISSUED:
        raise RuntimeError("Basic convolution pending frame already issued its single actual view")
    if frame[2] is None:
        if bias is not None: raise TypeError("Basic convolution acquired an undeclared bias participant")
    else:
        from .basic_tables import require_basic_table
        original = require_basic_table(bias, kind="embedding")
        if (frame[2].owner is not original[1] or original[1] not in domain._children
                or _table_for_owner(domain, original[7]) is not original[0]):
            raise TypeError("Basic convolution bias is not its actual separate privately born table")
    _CONV_VIEW_ISSUED[domain] = frame
    return domain


def require_basic_table_birth(domain, declaration, owner):
    require_basic_domain(domain)._require_origin()
    from .basic_brain_growth import _CURRENT as growth_current,require_basic_brain_growth_request
    growth=growth_current.get()
    if growth is not None and growth.domain is domain:
        source=require_basic_brain_growth_request(growth,growth.pending_request)
        if(source.table_declaration is not declaration or _GROWTH_RETURNS.get(source)is not owner
                or source.owner is not owner or owner not in domain._children):
            raise TypeError("Basic RMS growth view lacks its actual constructor RETURN/source role")
        return domain
    if (domain._phase not in ("birthing", "deferred") or not domain._busy or _BIRTH.get() is not domain
            or threading.get_ident() != domain._thread or owner not in domain._children
            or _table_for_owner(domain, owner.owner_id) is not declaration):
        raise TypeError("Basic table view has no actual same-domain unpublished owner issuer")
    return domain


class _BasicNativeLinearConstructor:
    """Exact original domain/birth issuer, not a configurable backend grant.

    The existing generic __new__ seam reaches this only while our actual
    declaration is being born. All other native types refuse BEFORE their
    legacy initializer, including embeddings/norms/convolutions/recurrence.
    """
    def __init__(self, key, domain):
        if key is not _KEY: raise TypeError("Basic native constructor has no public issuer")
        self.domain, self.thread, self.constructing, self.closed = domain, threading.get_ident(), False, False
        _LINEAR_BACKENDS.add(self)

    @contextmanager
    def activate(self):
        from .native_projection_construction import native_projection_construction
        if type(self) is not _BasicNativeLinearConstructor or self not in _LINEAR_BACKENDS:
            raise TypeError("Basic native constructor requires its actual private domain issuer")
        domain = require_basic_domain(self.domain)
        if (self not in _LINEAR_BACKENDS or self.closed or self.constructing or _LINEAR_BIRTH.get() is not None
                or self.thread != threading.get_ident() or domain._phase != "birthing" or domain._busy):
            raise RuntimeError("Basic native constructor requires its original unentered birth scope")
        token = _LINEAR_BIRTH.set(self)
        try:
            with native_projection_construction(self): yield self
        finally:
            self.closed = True
            _LINEAR_BIRTH.reset(token)

    def require_scope(self, domain):
        from .native_projection_construction import _FACTORY
        if (self not in _LINEAR_BACKENDS or self.closed or self.domain is not domain or _LINEAR_BIRTH.get() is not self
                or _FACTORY.get() is not self
                or self.thread != threading.get_ident() or _BIRTH.get() is not domain
                or not domain._busy or domain._phase != "birthing"):
            raise RuntimeError("Basic projection constructor lost its actual original domain birth")
        domain._require_origin()

    def construct(self, native_type, arguments, keywords):
        if type(self) is not _BasicNativeLinearConstructor or self not in _LINEAR_BACKENDS:
            raise TypeError("Basic native constructor requires its actual private domain issuer")
        self.require_scope(self.domain)
        from .model import PackedAdaptiveBitLinear
        if self.constructing: raise RuntimeError("Basic native initializer cannot reenter from an allocation callback")
        if native_type is not PackedAdaptiveBitLinear:
            raise TypeError("Basic linear-only constructor refuses this unsupported native operator family")
        source = self.domain._source
        if type(source) is not BasicBirthSource or source not in _SOURCES or source.domain is not self.domain:
            raise TypeError("Basic native projection requires its actual current private birth source")
        if type(arguments) is not tuple or len(arguments) > 3 or type(keywords) is not dict:
            raise TypeError("Basic native linear has another actual constructor signature")
        fields = ("in_features", "out_features", "bias")
        values = dict(zip(fields, arguments))
        for name, value in keywords.items():
            if name not in (*fields, "scale", "online_learning_rate") or name in values:
                raise TypeError("Basic native linear has unknown/duplicate constructor fields")
            values[name] = value
        if not {"in_features", "out_features"} <= set(values):
            raise TypeError("Basic native linear is missing its actual dimensions")
        declaration = source.declaration
        width, rows, bias = values["in_features"], values["out_features"], values.get("bias", False)
        if (type(width) is not int or type(rows) is not int or type(bias) is not bool
                or (width, rows, bias) != (declaration.layout.columns, declaration.layout.rows, declaration.layout.bias)):
            raise ValueError("Basic native linear differs from its exact declared owner geometry")
        scale = values.get("scale")
        if scale is None: scale = math.sqrt(3.0 / (width + rows))
        rate = values.get("online_learning_rate", 1.0)
        if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
                or type(rate) not in (int, float) or rate != 1.0):
            raise ValueError("Basic native linear requires its exact shared scale and Step-owned learning rate")
        encoded = b"".join(iter_pack_scales((scale,), 1, chunk_bytes=2))
        if encoded != source.scale:
            raise ValueError("Basic native linear scale differs from its declared canonical FP16 group scale")
        self.constructing = True
        try:
            return BasicPackedOwner(declaration.layout, policy=self.domain.policy,
                owner_id=declaration.qualified_name, kernel_directory=self.domain.kernel_directory, birth_source=source)
        finally: self.constructing = False


def _declarations(values):
    if type(values) is not tuple or not values:
        raise ValueError("Basic component needs a nonempty immutable matrix declaration inventory")
    names, result = set(), []
    for value in values:
        if type(value) is not BasicMatrixDeclaration or type(value.layout) is not BasicOwnerLayout:
            raise ValueError("Basic component declaration has another exact matrix layout")
        name = value.qualified_name
        if (type(name) is not str or not name or len(name) > 512
                or any(not part or not (part.isidentifier() or part.isdecimal()) for part in name.split("."))
                or name in names):
            raise ValueError("Basic component has a duplicate/invalid qualified matrix name")
        # Produce only two bounded bytes here, never a full scale vector.
        scale = b"".join(iter_pack_scales((value.shared_scale,), 1, chunk_bytes=2))
        names.add(name)
        result.append((value, scale))
    for name in names:
        if any(name.startswith(other + ".") for other in names if other != name):
            raise ValueError("Basic matrix declaration cannot also be another matrix's container")
    return tuple(result)


def require_basic_domain(value):
    if type(value) is not BasicNativeDomain or value not in _DOMAINS:
        raise TypeError("Basic domain requires its actual private component issuer")
    return value


def basic_brain_binding(domain):
    require_basic_domain(domain)
    original=_BRAIN_PLANS.get(domain)
    if original is None or _COMPONENT_ORIGINS.get(domain,(None,))[0]!="brain-v1":
        raise TypeError("domain has no actual private six-root brain binding")
    brain=original[1]()
    if brain is None or _COMPONENT_ORIGINS[domain][3]is not original[0]:raise RuntimeError("Basic brain/plan original binding retired or changed")
    return brain,original[0]


def basic_brain_cleanup_domain(brain):
    """Actual construction/retirement custody, never a coverage/read grant."""
    from .brain import AdaptiveBrain
    if type(brain)is not AdaptiveBrain:raise TypeError("Basic cleanup needs its actual original AdaptiveBrain")
    candidates=[domain for domain,record in tuple(_BRAIN_CLOSE_CUSTODY.items())
        if record[0]is brain and domain in _DOMAINS]
    if len(candidates)>1:raise RuntimeError("actual Brain retains multiple unresolved Basic domains")
    if not candidates:return None
    domain=candidates[0]
    original=_BRAIN_CLOSE_CUSTODY[domain]
    if(original[2]!=threading.get_ident()or domain.policy is not original[3]or domain.pager is not original[4]):
        raise RuntimeError("Basic cleanup changed its original host/policy/pager")
    for name,expected in(("resource_policy",original[3]),("core_pager",original[4])):
        actual=brain.__dict__.get(name,expected)
        if actual is not expected:raise RuntimeError("Basic actual Brain cleanup field was replaced: "+name)
    return domain


def basic_brain_is_closed(brain):
    """Only the actual final Brain.close ACK, never a caller/saved flag."""
    from .brain import AdaptiveBrain
    return type(brain)is AdaptiveBrain and brain in _BRAIN_CLOSED


def require_basic_host_ready(domain):
    """A retained actual host-capture failure cannot become callable state."""
    require_basic_domain(domain)
    recovery=_BRAIN_HOST_RECOVERY.get(domain)
    if recovery is not None:raise BasicOwnerCleanupPending(recovery[0],recovery[1])from recovery[1]
    return domain


def retain_basic_host_recovery(domain,host,error):
    from .basic_host_phase import require_basic_host_phase
    require_basic_domain(domain);require_basic_host_phase(host,domain)
    if not isinstance(error,BaseException):raise TypeError("Basic host recovery retains its actual original error")
    previous=_BRAIN_HOST_RECOVERY.get(domain)
    if previous is not None and previous[0]is not host:raise RuntimeError("Basic domain retains another original host recovery actor")
    _BRAIN_HOST_RECOVERY[domain]=host,error


def acknowledge_basic_host_recovery(domain,host,actor):
    from .basic_host_phase import require_basic_host_phase
    from .basic_batch_snapshot import _RESTORES
    require_basic_host_phase(host,domain)
    if(actor not in _RESTORES or actor.source.domain is not domain or actor.source._host is not host
            or actor.source._restoration is not actor):
        raise TypeError("Basic host recovery requires its actual enclosing original restoration actor")
    host.require_restored(actor)
    current=_BRAIN_HOST_RECOVERY.get(domain)
    if current is not None:
        if current[0]is not host:raise RuntimeError("Basic host recovery acknowledgment belongs to another actor")
        _BRAIN_HOST_RECOVERY.pop(domain)


def basic_domain_for_module(module):
    """Actual registered-node lookup; no caller attribute/backend flag."""
    owners=[owner for owner in module.modules()if type(owner)is BasicPackedOwner]
    if not owners:return None
    domains={_OWNER_DOMAINS.get(owner)for owner in owners}
    birth=_BIRTH.get()
    if None in domains and birth in _DOMAINS and birth._busy and birth._phase=="birthing"and all(owner in birth._children for owner in owners):
        return None # Genuine current construction still has its exact planned backend.
    if None in domains or len(domains)!=1:raise RuntimeError("module has unresolved/foreign Basic owner bindings")
    domain=require_basic_domain(next(iter(domains)))
    if not any(value is module for value in domain._nodes.values()):
        raise RuntimeError("Basic module is not its actual registered original domain node")
    return domain


def acknowledge_basic_brain_closed(brain,domain):
    """Root calls ONLY after its remaining pager/SQL/event close ACKs."""
    original=_BRAIN_CLOSE_CUSTODY.get(domain)
    if(original is None or original[0]is not brain or original[2]!=threading.get_ident()
            or domain not in _BRAIN_DOMAIN_CLOSED or domain._phase!="closed"):
        raise TypeError("Basic brain cleanup acknowledgment has no original retired-domain receipt")
    from .brain import AdaptiveBrain
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        if(caller is None or caller.f_code is not AdaptiveBrain.close.__code__
                or caller.f_locals.get("self")is not brain or caller.f_locals.get("basic_domain")is not domain):
            raise RuntimeError("Basic final cleanup ACK is only actual Brain.close's final lexical point")
    finally:del frame
    from .basic_connected_plan import BasicConnectedPlan
    connected=type(original[1])is BasicConnectedPlan
    if connected:
        component=_COMPONENT_ORIGINS.get(domain)
        if(component is None or component[0]!="brain-v1"or component[3]is not original[1]
                or original[1].source.domain is not domain):
            raise BasicSourceIntegrityError("Basic7 final cleanup lost its original domain/Source plan association")
    activities=_ROUTER_ACTIVITIES.get(domain)
    if activities is not None:
        from .basic_router_activity import require_retired_router_activity
        if activities is not domain._router_activities:
            raise BasicSourceIntegrityError("Basic final cleanup refuses a foreign router-activity list")
        for activity in activities:
            birth=activity.birth
            if activity.domain is not domain or birth is None or birth.domain is not domain:
                raise BasicSourceIntegrityError("Basic final cleanup changed an original router-activity domain")
            require_retired_router_activity(activity,birth)
    # No caller-owned brain attribute or saved Boolean may substitute for the
    # original host binding; retain it until the actual caller's final point.
    _BRAIN_CLOSED.add(brain)
    if brain.__dict__.get("_basic_native_domain")is domain:
        brain.__dict__.pop("_basic_native_domain")
    _BRAIN_CLOSE_CUSTODY.pop(domain);_BRAIN_BINDINGS.pop(domain,None);_BRAIN_PLANS.pop(domain,None)
    if connected:
        # Unlike a solo recipe, this actual plan owns a Source that points
        # back to its domain. A WeakKey value retaining that plan otherwise
        # keeps the closed Root/Brain alive even after the final real ACK.
        _COMPONENT_ORIGINS.pop(domain,None)
    # Both solo and connected Brain domains reach this exact private final
    # ACK only after every real router activity close. Do not let a weak-key
    # value -> closed activity -> SAME domain keep that retired Root alive.
    _ROUTER_ACTIVITIES.pop(domain,None)


def require_basic_component(value):
    """Actual source-fixed component inventory, never saved coverage flags."""
    domain = require_basic_domain(value)
    origin = _COMPONENT_ORIGINS.get(domain)
    if (origin is None or origin[0] not in ("matrix-v1", "tables-v1", "gains-v1", "convolutions-v1", "cfc-v1", "ltc-v1", "router-v1") or domain._declarations is not origin[2]
            or origin[0] == "matrix-v1" and origin[1] is not COVERAGE):
        raise TypeError("Basic component has no actual privately issued supported operator inventory")
    domain._inventory()
    return domain


def require_basic_birth_source(value, owner):
    from .basic_brain_growth import BasicBrainGrowthBirth,require_basic_brain_growth_birth
    if type(value)is BasicBrainGrowthBirth:return require_basic_brain_growth_birth(value,owner)
    from .basic_router_batch import BasicRouterBlockBirth,require_router_block_birth
    if type(value)is BasicRouterBlockBirth:return require_router_block_birth(value,owner)
    from .basic_substrate import BasicSubstrateBirth,require_basic_substrate_birth
    if type(value)is BasicSubstrateBirth:return require_basic_substrate_birth(value,owner)
    if type(value) is not BasicBirthSource or value not in _SOURCES:
        raise TypeError("Basic birth requires an actual privately issued canonical source")
    value.bind(owner)
    return value


def require_basic_deferred_custody(value, owner):
    from .basic_brain_growth import BasicBrainGrowthBirth,require_basic_brain_growth_deferred
    if type(value)is BasicBrainGrowthBirth:return require_basic_brain_growth_deferred(value,owner)
    if type(value) is not _DeferredOwnerCustody or value not in _DEFERRED:
        raise TypeError("Basic deferred custody requires its actual private restore constructor")
    value.require(owner)
    return value


def require_basic_cow_birth(pager,source,owner):
    """Only an actual private namespace may append on its REAL COW pager."""
    from .training_cow import TrainingCowPager
    from .basic_training_namespace import require_basic_private_namespace
    if type(pager)is not TrainingCowPager or source is None:return False
    domain=require_basic_domain(source.domain)
    namespace=require_basic_private_namespace(domain._namespace,domain)
    if(namespace.pager is not pager or domain.pager is not pager or pager.shared_resource_policy is not domain.policy
            or current_native_core_pager()is not pager or owner._native_loading_checkpoint):
        raise TypeError("Basic COW birth has another actual pager/domain/constructor")
    from .basic_brain_growth import BasicBrainGrowthBirth,require_basic_brain_growth_birth
    from .basic_substrate import BasicSubstrateBirth,require_basic_substrate_birth
    if type(source)is BasicBrainGrowthBirth:require_basic_brain_growth_birth(source,owner)
    elif type(source)is BasicSubstrateBirth:require_basic_substrate_birth(source,owner)
    else:raise TypeError("Basic private append has no actual closed growth/memory source")
    return True


def append_basic_brain_growth_owner(scope,source):
    from .basic_brain_growth import require_basic_brain_growth_request
    if require_basic_brain_growth_request(scope,source.request)is not source:
        raise TypeError("Basic growth append has another actual pre-issued source")
    domain=scope.domain;step=scope.step;snapshot=scope.snapshot
    previous=_GROWTH_RETURNS.get(source)
    if source.owner is not None and previous is not source.owner:
        raise BasicOwnerCleanupPending(source,RuntimeError("Basic growth retains its original partial initializer"))
    if previous is None:
        if step is not None:step._admitting=True
        try:
            with domain.pager.construction(from_checkpoint=scope.restore_source is not None):
                owner=BasicPackedOwner(source.declaration.layout,policy=domain.policy,owner_id=source.declaration.qualified_name,
                    kernel_directory=domain.kernel_directory,birth_source=source if scope.restore_source is None else None,
                    _deferred_custody=source if scope.restore_source is not None else None)
            _GROWTH_RETURNS[source]=owner # Only ACTUAL initializer RETURN.
        finally:
            if step is not None:step._admitting=False
    else:owner=previous
    if source.owner is not owner or scope.restore_source is None and not source.complete:
        raise BasicSourceIntegrityError("Basic growth has no actual complete constructor-return owner")
    name=owner.owner_id
    if domain._owners.get(name)not in(None,owner):raise RuntimeError("Basic growth cannot replace another same-name canonical owner")
    owner.train(False) # Actual new child only; explicit Step, never generic train(True).
    domain._owners[name]=owner;domain._nodes[name]=owner
    # Ordinary child constructors have not returned/installed their enclosing
    # expert/block yet. Bind ONLY this actual returned owner, not a fake tree.
    domain.pager.bind_names((("",domain._root),(name,owner)))
    if snapshot is not None:
        from .basic_packed_owner import _tensor_binding
        with domain.pager._lock,owner._claim_lock:
            if owner not in snapshot._states:
                snapshot._states[owner]=snapshot._expected_states[owner]=owner._canonical_state
                snapshot._metadata[owner]=owner._metadata()[:-2]
                snapshot._expected_bindings[owner]=tuple((key,_tensor_binding(value))for key,value in owner._canonical())
                snapshot._pins[owner]=domain.pager.pin_cpu_source(owner,expected_name=name,expected_policy=domain.policy)
                snapshot._claims.append(owner)
            owner._basic_learning_step=step;owner._phase="basic-learning"
        step.owners[name]=owner;step.controller.owners[name]=owner;step.controller.names[id(owner)]=name
        from .basic_router_batch import _sync_current_owner_frontier
        _sync_current_owner_frontier(snapshot)
    _OWNER_DOMAINS[owner]=domain
    source.registered=True
    return owner


def construct_basic_brain_growth_view(scope,request):
    from .basic_brain_growth import require_basic_brain_growth_request
    source=require_basic_brain_growth_request(scope,request)
    owner=append_basic_brain_growth_owner(scope,source)
    if request.kind=="linear":return owner
    if request.kind!="rms":raise TypeError("actual Basic growth supports only its source-fixed linear/RMS leaves")
    info=_BRAIN_PLANS[scope.domain];name=owner.owner_id
    for mapping,value in((info[2],source.table_declaration),(info[3],source.gain_declaration)):
        previous=mapping.get(name)
        if previous is not None and previous is not value:raise RuntimeError("Basic growth role cannot replace another issued leaf")
        mapping[name]=value
    from .basic_tables import create_basic_table_view
    from .basic_gains import create_basic_gain_view
    leaf=create_basic_table_view(scope.domain,source.table_declaration,owner)
    return create_basic_gain_view(scope.domain,source.gain_declaration,leaf)


def retire_basic_brain_growth_owner(scope,source,actor):
    from .basic_brain_growth import(require_basic_brain_growth,require_basic_brain_growth_source_custody,
        require_basic_brain_growth_retirement)
    require_basic_brain_growth(scope)
    require_basic_brain_growth_retirement(scope,actor,source)
    owner=require_basic_brain_growth_source_custody(source,scope)
    returned=_GROWTH_RETURNS.get(source)
    if returned is not None and(returned is not owner or source.owner is not owner):
        raise BasicSourceIntegrityError("Basic OLD append removal lost its actual constructor RETURN owner")
    source.retirement_actor=actor
    if owner is None:return
    if owner._active_source is not None or owner._active_update is not None:
        raise BasicOwnerCleanupPending(source,RuntimeError("Basic appended child retains its actual operation"))
    domain,step,snapshot=scope.domain,scope.step,scope.snapshot
    pin=snapshot._pins.get(owner)
    if pin is not None:pin.close();snapshot._pins.pop(owner,None)
    with owner._claim_lock:
        bound=owner.__dict__.get("_basic_learning_step")
        if bound not in(None,step):raise RuntimeError("Basic OLD removal refuses a foreign learning claim")
        if bound is step:owner.__dict__.pop("_basic_learning_step");owner._phase="idle"
    owner.close()
    for mapping in(domain._owners,domain._nodes,step.owners,step.controller.owners):
        existing=mapping.get(owner.owner_id)
        if existing is owner:mapping.pop(owner.owner_id)
        elif existing is not None:raise RuntimeError("Basic OLD growth removal refuses a foreign pointer")
    step.controller.names.pop(id(owner),None)
    for mapping in(snapshot._states,snapshot._metadata,snapshot._expected_states,snapshot._expected_bindings):mapping.pop(owner,None)
    if owner in snapshot._claims:snapshot._claims.remove(owner)
    if owner in domain._children:domain._children.remove(owner)
    current_domain=_OWNER_DOMAINS.get(owner)
    if current_domain is not None and current_domain is not domain:
        raise RuntimeError("Basic OLD growth removal refuses a foreign domain binding")
    _OWNER_DOMAINS.pop(owner,None);_GROWTH_RETURNS.pop(source,None)
    info=_BRAIN_PLANS[domain]
    for mapping,expected in((info[2],source.table_declaration),(info[3],source.gain_declaration)):
        current=mapping.get(owner.owner_id)
        if current is not None and current is not expected:
            raise RuntimeError("Basic OLD growth removal refuses a foreign issued role")
        if current is expected and current is not None:mapping.pop(owner.owner_id)
    from .basic_router_batch import _sync_current_owner_frontier
    _sync_current_owner_frontier(snapshot)


def _private_domain_for_namespace(namespace, pager, working):
    """The actual issued COW participant's domain, never a saved-mode flag.

    This borrows the SAME sealed module tree. It does not mint broader view
    coverage, a new brain, or authority over the original owned generator.
    Its RAM/control custody is already held by the exact namespace before
    constructing any of these small runtime fields.
    """
    from .basic_training_namespace import require_basic_namespace_preparation
    from .training_cow import TrainingCowPager
    from .working_attention_paging import WorkingAttentionPager
    require_basic_namespace_preparation(namespace)
    source = namespace.original
    if (type(pager) is not TrainingCowPager or pager is not namespace.pager
            or pager.shared_resource_policy is not source.policy
            or type(working) is not WorkingAttentionPager or working is not namespace.working
            or working.resource_policy is not source.policy or working._closed
            or namespace.private_domain is not None):
        raise TypeError("Basic private domain requires its actual pre-admitted COW/runtime participants")
    private = object.__new__(BasicNativeDomain)
    # Retain before constructing its generator or publishing any registry
    # pointer, so a failed/ACK-lost initialization has an exact cleanup owner.
    namespace.private_domain = private
    private.policy, private.pager, private._declarations = source.policy, pager, source._declarations
    private._thread, private._phase, private._busy, private._drawing = source._thread, "preparing", False, False
    private._lease, private._source, private._snapshot, private._restore_guard = None, None, None, None
    private._root, private._root_origin, private._nodes = source._root, source._root_origin, source._nodes
    private._owners, private._children = dict(source._owners), list(source._children)
    private.source_id, private._restoring, private._rng_ready = source.source_id, False, False
    private.kernel_directory = source.kernel_directory
    private._generator, private._expected_rng, private._before_rng = None, None, None
    private._connected_rng_bank=None
    private._drawn_trits, private._learning_head = source._drawn_trits, (0, None)
    private._learning_step, private._batch_snapshot, private._working_pager = None, None, working
    private._namespace = namespace
    private._cfc_activity=dict(_CFC_ACTIVITY_ORIGINS[source])
    _CFC_ACTIVITY_ORIGINS[private]=private._cfc_activity
    private._ltc_activity = dict(_LTC_ACTIVITY_ORIGINS[source])
    _LTC_ACTIVITY_ORIGINS[private] = private._ltc_activity
    private._router_activities=[]
    _ROUTER_ACTIVITIES[private]=private._router_activities
    private._origin = source.policy, pager, private._declarations, source.source_id, source._thread, private.kernel_directory
    _DOMAINS.add(private)
    component = _COMPONENT_ORIGINS.get(source)
    if component is None: raise TypeError("Basic private domain lost its actual component issuer")
    _COMPONENT_ORIGINS[private] = component
    if component[0]=="brain-v1":
        info=_BRAIN_PLANS[source]
        _BRAIN_PLANS[private]=info[0],info[1],dict(info[2]),dict(info[3]),dict(info[4]),info[5]
    if component[0] == "convolutions-v1": _CONV_STAMPS[private] = _CONV_STAMPS[source]
    private._generator = torch.Generator(device="cpu")
    _GENERATORS[private] = private._generator
    if source._connected_rng_bank is not None:
        from .basic_connected_rng import prepare_basic_connected_namespace_rng
        prepare_basic_connected_namespace_rng(namespace,private)
    else:private._generator.set_state(namespace._rng)
    private._expected_rng, private._before_rng = private._rng_state(), private._rng_state()
    private._rng_ready = True
    if source._learning_head[0] != 0:
        private._learning_head = (source._learning_head[0],
            tuple((name, owner._canonical_state) for name, owner in private._owners.items()),
            hashlib.sha256(private._expected_rng.numpy().tobytes()).hexdigest())
    from .basic_training_namespace import prepare_basic_namespace_tree
    prepare_basic_namespace_tree(namespace,private)
    from .basic_router import prepare_basic_router_namespace
    prepare_basic_router_namespace(namespace,private)
    from .basic_substrate import prepare_basic_substrate_namespace
    memory=prepare_basic_substrate_namespace(namespace,private)
    if memory is not None:private._root._modules["memory"]=memory.private_root
    private._nodes.clear();private._nodes.update(private._root.named_modules())
    if component[0]=="brain-v1":
        from .basic_brain_factory import prepare_basic_brain_control_namespace,bind_private_basic_brain_forest
        prepare_basic_brain_control_namespace(namespace,private)
        if source._connected_rng_bank is not None:
            from .basic_connected_activity import bind_basic_connected_activity_namespace
            bind_basic_connected_activity_namespace(namespace,private)
        bind_private_basic_brain_forest(namespace,private)
    private._inventory(); private._require_rng()
    for owner in private._owners.values():
        if _OWNER_DOMAINS.get(owner) is not source:
            raise BasicSourceIntegrityError("Basic private domain lost its original module/domain association")
    for owner in private._owners.values(): _OWNER_DOMAINS[owner] = private
    private._phase = "ready"
    return private


class _DeferredOwnerCustody:
    def __init__(self, key, domain, declaration):
        if key is not _RESTORE_KEY: raise TypeError("Basic deferred owner custody has no public issuer")
        self.domain, self.declaration, self.owner = domain, declaration, None
        _DEFERRED.add(self)

    def require(self, owner):
        domain = require_basic_domain(self.domain)
        if (self not in _DEFERRED or not domain._restoring or _BIRTH.get() is not domain
                or domain._source is not self or domain._phase != "deferred"
                or threading.get_ident() != domain._thread or current_native_core_pager() is not domain.pager
                or type(owner) is not BasicPackedOwner or not owner._native_loading_checkpoint
                or owner._policy is not domain.policy or owner._pager is not domain.pager
                or owner.layout is not self.declaration.layout or owner.owner_id != self.declaration.qualified_name):
            raise RuntimeError("Basic deferred custody lost its actual same-domain constructor")
        if self.owner is None:
            self.owner = owner
            domain._children.append(owner)
        elif self.owner is not owner: raise RuntimeError("Basic deferred custody belongs to another owner")
        domain._restore_guard.require()


class BasicBirthSource:
    """Actual domain/generator/constructor-bound bounded canonical stream."""
    def __init__(self, key, domain, declaration, scale):
        if key is not _KEY: raise TypeError("Basic birth sources have no public/serialized constructor")
        self.domain, self.declaration, self.scale = domain, declaration, scale
        self.owner, self.before_rng, self.complete = None, domain._rng_state(), False
        _SOURCES.add(self)

    def bind(self, owner):
        domain = self.domain
        require_basic_domain(domain)
        if (self.complete or _BIRTH.get() is not domain or domain._phase != "birthing"
                or domain._source is not self or threading.get_ident() != domain._thread
                or current_native_core_pager() is not domain.pager
                or type(owner) is not BasicPackedOwner or owner._pager is not domain.pager
                or owner._policy is not domain.policy or owner.layout is not self.declaration.layout
                or owner.owner_id != self.declaration.qualified_name or owner._native_loading_checkpoint):
            raise RuntimeError("Basic birth source lost its exact actual domain/constructor binding")
        if self.owner is None:
            self.owner = owner
            domain._children.append(owner)  # Before the first fallible owner admission.
        elif self.owner is not owner:
            raise RuntimeError("Basic birth source cannot initialize another owner")
        domain._require_rng()

    def require(self, owner):
        if self not in _SOURCES: raise TypeError("unissued Basic birth source")
        self.bind(owner)

    def _trits(self, count, *, bias=False):
        domain = self.domain
        remaining = count
        table = _table_for_owner(domain, self.declaration.qualified_name)
        cfc_bias=bias and _COMPONENT_ORIGINS[domain][0]in("cfc-v1","router-v1")
        ltc_level = None
        brain_level=None
        if _COMPONENT_ORIGINS[domain][0]=="brain-v1":
            levels=_BRAIN_PLANS[domain][4].get(self.declaration.qualified_name,(None,None))
            brain_level=levels[1]if bias else levels[0]
        if _COMPONENT_ORIGINS[domain][0] == "ltc-v1":
            from .basic_ltc_layout import ltc_owner_recipes
            recipe = next(item for view in _COMPONENT_ORIGINS[domain][3] for item in ltc_owner_recipes(view)
                if item.qualified_name == self.declaration.qualified_name)
            ltc_level = recipe.bias_initial_level if bias else recipe.weight_initial_level
        position = 0
        while remaining:
            self.require(self.owner)
            take = min(128, remaining)
            if brain_level is not None:
                values=repeat(brain_level,take)
            elif ltc_level is not None:
                values = repeat(ltc_level, take)
            elif cfc_bias or table is not None and table.initial_level is not None:
                values = repeat(0 if cfc_bias else table.initial_level, take)
            else:
                domain._drawing = True
                try:
                    drawn = torch.randint(0, 3, (take,), dtype=torch.int8, device="cpu", generator=domain._generator)
                    domain._expected_rng = domain._rng_state()
                    domain._drawn_trits += take
                finally: domain._drawing = False
                values = (value - 1 for value in drawn.tolist())
            for value in values:
                yield 0 if (table is not None and table.padding_index is not None
                    and position // table.dimensions == table.padding_index) else value
                position += 1
            remaining -= take

    def fill(self, owner):
        self.require(owner)
        result = []
        streams = [("_basic_codes", "_basic_scales_le", owner.layout.weights)]
        if owner.layout.bias_stream is not None:
            streams.append(("_basic_bias_codes", "_basic_bias_scales_le", owner.layout.bias_stream))
        scale = struct.unpack("<e", self.scale)[0]
        bindings = owner._inventory(), owner._metadata()
        for codes, scales, spec in streams:
            for name, chunks in ((codes, iter_pack_trits(self._trits(spec.count,bias=codes=="_basic_bias_codes"), spec.count)),
                    (scales, iter_pack_shared_scale(scale, spec.groups))):
                target, offset, digest = owner._buffers[name], 0, hashlib.sha256()
                for chunk in chunks:
                    self.require(owner)
                    if (owner._inventory(), owner._metadata()) != bindings:
                        raise BasicSourceIntegrityError("Basic birth changed its original target inventory/control binding")
                    digest.update(chunk)  # Generated original, BEFORE the target copy.
                    owner._require_window()
                    owner._window[:len(chunk)] = chunk
                    with torch.no_grad():
                        target[offset:offset + len(chunk)].copy_(owner._window_tensor[:len(chunk)])
                    if (owner._inventory(), owner._metadata()) != bindings:
                        raise BasicSourceIntegrityError("Basic birth copy changed its original target binding")
                    offset += len(chunk)
                if offset != target.numel() or owner._digest(target) != digest.digest():
                    raise BasicSourceIntegrityError("Basic canonical target differs from its original generated stream")
                result.append((name, digest.digest()))
        self.require(owner)
        return tuple(result)

    def finish(self, owner):
        self.require(owner)
        self.complete = True


class BasicNativeDomain:
    """Source-fixed component coverage; not a whole-brain readiness marker."""
    def __init__(self, key, policy, pager, declarations, *, seed, source_id=None, restore_guard=None, kernel_directory=None,
            _table_views=None, _gain_views=None, _convolution_views=None, _cfc_views=None, _ltc_views=None, _router_views=None,
            _brain_plan=None,_actual_brain=None):
        if key is not _KEY and key is not _RESTORE_KEY: raise TypeError("Basic domains require their actual factory/restore issuer")
        if type(policy) is not ResourcePolicy or type(pager) is not NativeCorePager or pager.shared_resource_policy is not policy:
            raise ValueError("Basic domain requires the same actual ResourcePolicy/native pager")
        with pager._lock:
            if pager._closed or pager._owners:
                raise ValueError("Basic component construction requires its actual fresh exclusive native pager")
        self.policy, self.pager, self._declarations = policy, pager, declarations
        self._thread, self._phase = threading.get_ident(), "preparing"
        self._lease, self._generator, self._expected_rng, self._before_rng = None, None, None, None
        self._source, self._snapshot, self._root, self._children = None, None, None, []
        self._root_origin, self._nodes = None, {}
        self._owners, self._drawn_trits, self._drawing, self._busy = {}, 0, False, False
        self._learning_step, self._learning_head, self._namespace = None, (0, None), None
        self._batch_snapshot, self._working_pager = None, None
        self._cfc_activity={}
        _CFC_ACTIVITY_ORIGINS[self]=self._cfc_activity
        self._router_activities=[];_ROUTER_ACTIVITIES[self]=self._router_activities
        self._ltc_activity = {}
        _LTC_ACTIVITY_ORIGINS[self] = self._ltc_activity
        self._restoring, self._rng_ready = key is _RESTORE_KEY, False
        self._connected_rng_bank=None
        self._restore_guard = restore_guard
        self.source_id = uuid.uuid4().hex if source_id is None else source_id
        # Python installation/test-build dependency only. It never enters a
        # saved record and the ordinary loader still verifies actual ABI/SHA.
        self.kernel_directory = None if kernel_directory is None else Path(kernel_directory)
        identity = policy, pager, declarations, self.source_id, self.kernel_directory
        self._origin = policy, pager, declarations, self.source_id, self._thread, self.kernel_directory
        _DOMAINS.add(self); _CUSTODY.add(self)
        _COMPONENT_ORIGINS[self] = "matrix-v1", COVERAGE, declarations
        if _table_views is not None and _convolution_views is None:
            from .basic_table_layout import TABLE_COVERAGE
            expected = _table_declarations(_table_views)
            if expected != declarations: raise ValueError("Basic table component changed its exact owner declarations")
            _COMPONENT_ORIGINS[self] = "tables-v1", TABLE_COVERAGE, declarations, _table_views
        if _gain_views is not None:
            from .basic_gain_layout import GAIN_COVERAGE
            expected, leaves = _gain_declarations(_gain_views)
            if expected != declarations or _table_views is None or leaves != _table_views:
                raise ValueError("Basic gain component changed its exact canonical child declarations")
            _COMPONENT_ORIGINS[self] = "gains-v1", GAIN_COVERAGE, declarations, _table_views, _gain_views
        if _convolution_views is not None:
            expected, leaves = _convolution_declarations(_convolution_views)
            if expected != declarations or _table_views != leaves or _gain_views is not None:
                raise ValueError("Basic convolution changed its exact original two-owner inventory")
            _COMPONENT_ORIGINS[self] = "convolutions-v1", CONVOLUTION_COVERAGE, declarations, _table_views, _convolution_views
            # Frozen dataclass DATA is not live authority: capture immutable
            # field values BEFORE the first real domain allocation callback.
            _CONV_STAMPS[self] = tuple(_convolution_stamp(value) for value in _convolution_views)
        if _cfc_views is not None:
            from .basic_liquid_layout import CFC_COVERAGE
            if _cfc_declarations(_cfc_views)!=declarations or any(v is not None for v in(_table_views,_gain_views,_convolution_views)):
                raise ValueError("CfC component differs from exact three-projection declarations")
            _COMPONENT_ORIGINS[self]="cfc-v1",CFC_COVERAGE,declarations,_cfc_views
        if _ltc_views is not None:
            from .basic_ltc_layout import LTC_COVERAGE
            if _ltc_declarations(_ltc_views) != declarations or any(value is not None for value in
                    (_table_views, _gain_views, _convolution_views, _cfc_views)):
                raise ValueError("LTC component differs from its exact five direct plain owners")
            _COMPONENT_ORIGINS[self] = "ltc-v1", LTC_COVERAGE, declarations, _ltc_views
        if _router_views is not None:
            from .basic_router_layout import ROUTER_COVERAGE
            if _router_declarations(_router_views)!=declarations or any(value is not None for value in
                    (_table_views,_gain_views,_convolution_views,_cfc_views,_ltc_views)):
                raise ValueError("plain router must own its exact two-projection/fixed LIF declaration")
            _COMPONENT_ORIGINS[self]="router-v1",ROUTER_COVERAGE,declarations,_router_views
        if _brain_plan is not None:
            from .basic_brain_factory import require_basic_brain_plan
            require_basic_brain_plan(_brain_plan)
            from .brain import AdaptiveBrain
            if(type(_actual_brain)is not AdaptiveBrain or _declarations(_brain_plan.owner_declarations)!=declarations
                    or any(value is not None for value in(_table_views,_gain_views,_convolution_views,_cfc_views,_ltc_views,_router_views))):
                raise TypeError("full Basic birth needs actual Brain and private exact-plan inventory")
            tables,gains,levels={},{},{}
            from .basic_table_layout import validate_table_declaration
            from .basic_gain_layout import gain_leaf
            from .basic_convolution_layout import convolution_bias_declaration
            for request in _brain_plan.requests:
                d=request.declaration
                if request.kind in("embedding","column-codebook"):
                    tables[validate_table_declaration(d)[0]]=d
                elif request.kind in("rms","scalar"):
                    leaf=gain_leaf(d);name=validate_table_declaration(leaf)[0];tables[name]=leaf;gains[name]=d
                elif request.kind=="convolution":
                    leaf=convolution_bias_declaration(d)
                    if leaf is not None:tables[validate_table_declaration(leaf)[0]]=leaf
                if request.kind=="linear":levels[d.qualified_name]=request.initial_level,0
                elif request.kind in("cfc","router"):
                    names=(d.module_name+"."+role for role in(("candidate","gate","time_constant")if request.kind=="cfc"else("input_projection","output_projection")))
                    for name in names:levels[name]=None,0
                elif request.kind=="ltc":
                    from .basic_ltc_layout import ltc_owner_recipes
                    for recipe in ltc_owner_recipes(d):levels[recipe.qualified_name]=recipe.weight_initial_level,recipe.bias_initial_level
            _BRAIN_PLANS[self]=_brain_plan,weakref.ref(_actual_brain),tables,gains,levels,_brain_plan.build_roots
            _COMPONENT_ORIGINS[self]="brain-v1",(),declarations,_brain_plan
        if self._restoring:
            from .basic_native_state import require_basic_restore_guard
            require_basic_restore_guard(restore_guard, self, bind_only=True)
        self._busy = True
        try:
            # Includes tree/records, private MT state/checkpoints, codec's
            # simultaneous <=64KiB chunks, and transient <=128-trit activity.
            namespace_nodes = 1 + sum(declaration.qualified_name.count(".") + 1 for declaration, _scale in declarations)
            auxiliary=0 if _brain_plan is None else _safe_bytes(_brain_plan.auxiliary_reservation_bytes)
            self._lease = policy.reserve_ram(_safe_bytes(6 * 65536 + len(declarations) * 16384 + namespace_nodes * 2048+auxiliary),
                "Basic actual domain/generator/birth metadata")
            if (self.policy is not identity[0] or self.pager is not identity[1]
                    or self._declarations is not identity[2] or self.source_id != identity[3]
                    or self.kernel_directory is not identity[4]):
                raise BasicSourceIntegrityError("Basic first domain admission changed its original factory binding")
            if _brain_plan is not None:
                require_basic_brain_plan(_brain_plan)
                if _brain_plan.auxiliary_reservation_bytes!=auxiliary:
                    raise BasicSourceIntegrityError("Basic actual nonweight constructor reservation changed")
            if self._restoring:
                from .basic_native_state import require_basic_restore_guard
                require_basic_restore_guard(restore_guard, self)
            self._require_exclusive_pager()
            self._generator = torch.Generator(device="cpu")
            _GENERATORS[self] = self._generator
            if not self._restoring:
                if type(seed) is not int or not 0 <= seed < 1 << 63: raise ValueError("Basic birth seed must be an exact nonnegative int64")
                self._generator.manual_seed(seed)
                self._before_rng = self._rng_state()
                self._expected_rng = self._rng_state()
                self._rng_ready = True
            self._phase = "deferred" if self._restoring else "birthing"
        except BaseException as error:
            self._phase = "failed"
            error.retirement_owner = self
            raise
        finally: self._busy = False

    @classmethod
    def component(cls, policy, pager, declarations, *, seed, kernel_directory=None):
        normalized = _declarations(declarations)
        domain = cls(_KEY, policy, pager, normalized, seed=seed, kernel_directory=kernel_directory)
        try:
            domain._construct()
            return domain
        except BaseException as error:
            domain._phase = "failed"
            error.retirement_owner = domain
            raise

    @classmethod
    def native_linear_component(cls, policy, pager, declarations, *, seed, kernel_directory=None):
        """Real old-constructor seam -> fresh Basic owners, not whole coverage.

        Canonical owner IDs/bytes and existing component MSS DATA are exactly
        the matrix contract; only this trusted lexical constructor is new.
        """
        normalized = _declarations(declarations)
        domain = cls(_KEY, policy, pager, normalized, seed=seed, kernel_directory=kernel_directory)
        constructor = _BasicNativeLinearConstructor(_KEY, domain)
        try:
            with constructor.activate(): domain._construct()
            return domain
        except BaseException as error:
            domain._phase = "failed"
            error.retirement_owner = domain
            raise

    @classmethod
    def native_table_component(cls, policy, pager, views, *, seed, kernel_directory=None):
        normalized = _table_declarations(views)
        domain = cls(_KEY, policy, pager, normalized, seed=seed, kernel_directory=kernel_directory, _table_views=views)
        constructor = _BasicNativeTableConstructor(_KEY, domain)
        try:
            with constructor.activate(): domain._construct()
            return domain
        except BaseException as error:
            domain._phase = "failed"; error.retirement_owner = domain
            raise

    @classmethod
    def native_gain_component(cls, policy, pager, views, *, seed, kernel_directory=None):
        normalized, leaves = _gain_declarations(views)
        domain = cls(_KEY, policy, pager, normalized, seed=seed, kernel_directory=kernel_directory,
            _table_views=leaves, _gain_views=views)
        constructor = _BasicNativeGainConstructor(_KEY, domain)
        try:
            with constructor.activate(): domain._construct()
            return domain
        except BaseException as error:
            domain._phase = "failed"; error.retirement_owner = domain
            raise

    @classmethod
    def native_convolution_component(cls, policy, pager, views, *, seed, kernel_directory=None):
        normalized, leaves = _convolution_declarations(views)
        domain = cls(_KEY, policy, pager, normalized, seed=seed, kernel_directory=kernel_directory,
            _table_views=leaves, _convolution_views=views)
        constructor = _BasicNativeConvolutionConstructor(_KEY, domain)
        try:
            with constructor.activate(): domain._construct()
            return domain
        except BaseException as error:
            domain._phase = "failed"; error.retirement_owner = domain
            raise

    @classmethod
    def native_cfc_component(cls,policy,pager,views,*,seed,kernel_directory=None):
        domain=cls(_KEY,policy,pager,_cfc_declarations(views),seed=seed,kernel_directory=kernel_directory,_cfc_views=views)
        try:
            with _BasicCfCConstructor(_KEY,domain).activate():domain._construct()
            return domain
        except BaseException as error:domain._phase="failed";error.retirement_owner=domain;raise

    @classmethod
    def native_ltc_component(cls, policy, pager, views, *, seed, kernel_directory=None):
        domain = cls(_KEY, policy, pager, _ltc_declarations(views), seed=seed,
            kernel_directory=kernel_directory, _ltc_views=views)
        try:
            with _BasicLtcConstructor(_KEY, domain).activate(): domain._construct()
            return domain
        except BaseException as error:
            domain._phase = "failed"; error.retirement_owner = domain
            raise

    @classmethod
    def native_router_component(cls,policy,pager,views,*,seed,kernel_directory=None):
        domain=cls(_KEY,policy,pager,_router_declarations(views),seed=seed,kernel_directory=kernel_directory,_router_views=views)
        try:
            with _BasicRouterConstructor(_KEY,domain).activate():domain._construct()
            return domain
        except BaseException as error:
            domain._phase="failed";error.retirement_owner=domain
            raise

    @classmethod
    def restore_connected_domain(cls,policy,pager,plan,*,actual_brain,restore_guard,kernel_directory=None):
        """Exact connected Source -> SAME unpublished/deferred domain.

        Not a public constructor or a loaded receipt. Original-role loading,
        plain memory/current topology and complete bank readback must finish
        before the existing publication seam can permit any computation.
        """
        from .basic_connected_plan import require_basic_connected_plan
        from .basic_connected_factory import require_basic_connected_source
        require_basic_connected_plan(plan);require_basic_connected_source(restore_guard)
        if(restore_guard.plan is not plan or restore_guard.policy is not policy or restore_guard.pager is not pager
                or restore_guard.source_id!=actual_brain.brain_id):
            raise TypeError("Basic connected deferred birth changed its actual original Source/host/policy/pager")
        domain=object.__new__(cls)
        _BRAIN_BINDINGS[domain]=weakref.ref(actual_brain),plan,threading.get_ident()
        _BRAIN_CLOSE_CUSTODY[domain]=actual_brain,plan,threading.get_ident(),policy,pager
        try:
            cls.__init__(domain,_RESTORE_KEY,policy,pager,_declarations(plan.owner_declarations),seed=None,
                source_id=restore_guard.source_id,restore_guard=restore_guard,kernel_directory=kernel_directory,
                _brain_plan=plan,_actual_brain=actual_brain)
            from .basic_connected_rng import prepare_basic_connected_rng
            prepare_basic_connected_rng(domain,restore_guard,restore_guard.rng_states())
            domain._before_rng=domain._rng_state();domain._expected_rng=domain._rng_state()
            domain._construct()
            require_basic_connected_source(restore_guard,domain)
            return domain
        except BaseException as error:
            if domain in _DOMAINS:domain._phase="failed";error.retirement_owner=domain
            else:
                _BRAIN_BINDINGS.pop(domain,None);_BRAIN_CLOSE_CUSTODY.pop(domain,None)
                error.retirement_owner=restore_guard
            raise

    @classmethod
    def restore_brain_domain(cls,policy,pager,plan,*,actual_brain,restore_guard,kernel_directory=None):
        """Actual verified Root loader, no random birth/default learned bytes."""
        from .basic_brain_factory import require_basic_brain_plan
        from .basic_brain_restore import require_basic_brain_restore_guard
        require_basic_brain_plan(plan);require_basic_brain_restore_guard(restore_guard)
        if(restore_guard.policy is not policy or restore_guard.pager is not pager
                or restore_guard.source_id!=actual_brain.brain_id):
            raise TypeError("Basic full deferred construction changed its actual selected source/policy/pager")
        domain=object.__new__(cls)
        _BRAIN_BINDINGS[domain]=weakref.ref(actual_brain),plan,threading.get_ident()
        _BRAIN_CLOSE_CUSTODY[domain]=actual_brain,plan,threading.get_ident(),policy,pager
        try:
            cls.__init__(domain,_RESTORE_KEY,policy,pager,_declarations(plan.owner_declarations),seed=None,
                source_id=restore_guard.source_id,restore_guard=restore_guard,kernel_directory=kernel_directory,
                _brain_plan=plan,_actual_brain=actual_brain)
            domain._construct() # Actual six-root constructor, still unpublished/deferred.
            restore_guard.require()
            return domain
        except BaseException as error:
            if domain in _DOMAINS:domain._phase="failed";error.retirement_owner=domain
            else:
                _BRAIN_BINDINGS.pop(domain,None);_BRAIN_CLOSE_CUSTODY.pop(domain,None)
                error.retirement_owner=restore_guard
            raise

    @classmethod
    def brain_domain(cls,policy,pager,plan,*,seed,actual_brain,kernel_directory=None):
        from .basic_brain_factory import require_basic_brain_plan
        require_basic_brain_plan(plan)
        domain=object.__new__(cls)
        _BRAIN_BINDINGS[domain]=weakref.ref(actual_brain),plan,threading.get_ident()
        _BRAIN_CLOSE_CUSTODY[domain]=actual_brain,plan,threading.get_ident(),policy,pager
        try:
            cls.__init__(domain,_KEY,policy,pager,_declarations(plan.owner_declarations),seed=seed,
                source_id=actual_brain.brain_id,kernel_directory=kernel_directory,_brain_plan=plan,_actual_brain=actual_brain)
            domain._construct_brain();return domain
        except BaseException as error:
            if domain in _DOMAINS:
                domain._phase="failed";error.retirement_owner=domain
            else:
                _BRAIN_BINDINGS.pop(domain,None);_BRAIN_CLOSE_CUSTODY.pop(domain,None)
            raise

    def _rng_state(self):
        self._require_origin()
        if type(self._generator) is not torch.Generator or _GENERATORS.get(self) is not self._generator or self._generator.device.type != "cpu":
            raise BasicSourceIntegrityError("Basic domain lost its actual original private CPU generator")
        if self._connected_rng_bank is not None:
            from .basic_connected_rng import basic_connected_rng_bank
            return basic_connected_rng_bank(self).state()
        value = self._generator.get_state()
        if type(value) is not torch.Tensor or value.dtype != torch.uint8 or value.device.type != "cpu" or value.ndim != 1 or value.numel() > 65536:
            raise RuntimeError("Basic actual CPU generator has an unsupported bounded state")
        return value

    def _install_rng_state(self,value,*,actor=None):
        """Storage half of the EXISTING publication/OLD authority only."""
        self._require_origin()
        if self._connected_rng_bank is not None:
            from .basic_connected_rng import basic_connected_rng_bank
            from .basic_batch_snapshot import _Publication,_Restoration,BasicBatchSnapshot
            frame=inspect.currentframe()
            try:
                caller=None if frame is None else frame.f_back
                if type(actor)is _Publication:
                    valid=(caller is not None and caller.f_code is _Publication.install_rng.__code__
                        and caller.f_locals.get("self")is actor and actor.source.domain is self)
                elif type(actor)is _Restoration:
                    valid=(caller is not None and caller.f_code is BasicBatchSnapshot.restore.__code__
                        and caller.f_locals.get("self")is actor.source and actor.source.domain is self)
                else:valid=False
                if not valid:raise TypeError("Basic bank setter requires its actual original publication/OLD call")
            finally:del frame
            basic_connected_rng_bank(self).install(value,actor=actor)
        else:self._generator.set_state(value)

    def _require_origin(self):
        origin = self._origin
        if (self.policy is not origin[0] or self.pager is not origin[1] or self._declarations is not origin[2]
                or self.source_id != origin[3] or self._thread != origin[4] or self.kernel_directory is not origin[5]):
            raise BasicSourceIntegrityError("Basic original domain policy/pager/inventory/source identity changed")
        if _CFC_ACTIVITY_ORIGINS.get(self)is not self._cfc_activity:
            raise BasicSourceIntegrityError("Basic original recurrent DATA custody map changed")
        if _LTC_ACTIVITY_ORIGINS.get(self) is not self._ltc_activity:
            raise BasicSourceIntegrityError("Basic original LTC DATA custody map changed")
        component = _COMPONENT_ORIGINS.get(self)
        if component is not None and component[0] == "convolutions-v1":
            if tuple(_convolution_stamp(value) for value in component[4]) != _CONV_STAMPS.get(self):
                raise BasicSourceIntegrityError("Basic convolution changed its original pre-callback geometry/control values")

    def _require_exclusive_pager(self):
        self._require_origin()
        with self.pager._lock:
            if self.pager._closed or any(module not in self._children for module in self.pager._owners):
                raise BasicSourceIntegrityError("Basic component pager contains another actual owner's lifecycle")

    def _require_rng(self):
        if not self._rng_ready or not torch.equal(self._rng_state(), self._expected_rng):
            raise BasicSourceIntegrityError("Basic original privately owned generator frontier changed")

    @property
    def root(self):
        self.require_ready()
        return self._root

    @property
    def owners(self):
        self.require_ready()
        return tuple(self._owners.items())

    @property
    def coverage(self):
        origin = _COMPONENT_ORIGINS.get(self)
        if origin is None: raise TypeError("Basic coverage has no actual private component issuer")
        return origin[1]

    def require_brain_coverage(self):
        require_basic_domain(self)
        if _COMPONENT_ORIGINS.get(self,(None,))[0]=="brain-v1":
            from .basic_brain_factory import require_basic_brain_forest,require_basic_brain_runtime
            require_basic_brain_forest(self)
            require_basic_brain_runtime(self)
            return self
        raise RuntimeError("Basic MATRIX COMPONENT is not a whole brain; complete projection/view factory, training namespace and lifecycle remain unqualified")

    def _construct(self):
        if _COMPONENT_ORIGINS[self][0]=="brain-v1":return self._construct_brain()
        if _COMPONENT_ORIGINS[self][0]=="router-v1":return self._construct_router()
        if _COMPONENT_ORIGINS[self][0] == "ltc-v1": return self._construct_ltc()
        if _COMPONENT_ORIGINS[self][0]=="cfc-v1":return self._construct_cfc()
        if _COMPONENT_ORIGINS[self][0] == "convolutions-v1": return self._construct_convolutions()
        if self._busy or self._phase not in ("birthing", "deferred"): raise RuntimeError("Basic construction cannot reenter")
        self._busy = True
        token = _BIRTH.set(self)
        try:
            self._root = torch.nn.Module()
            self._root_origin, self._nodes = self._root, {"": self._root}
            places = {}
            for declaration, _scale in self._declarations:
                parent = self._root
                parts = declaration.qualified_name.split(".")
                path = []
                for part in parts:
                    path.append(part)
                    if part not in parent._modules: parent.add_module(part, torch.nn.Module())
                    previous, parent = parent, parent._modules[part]
                    self._nodes[".".join(path)] = parent
                places[declaration.qualified_name] = previous, parts[-1]
            with self.pager.construction(from_checkpoint=self._restoring):
                for declaration, scale in self._declarations:
                    source = (_DeferredOwnerCustody(_RESTORE_KEY, self, declaration) if self._restoring
                        else BasicBirthSource(_KEY, self, declaration, scale))
                    self._source = source
                    constructor = _LINEAR_BIRTH.get()
                    table = _table_for_owner(self, declaration.qualified_name)
                    table_constructor = _TABLE_BIRTH.get()
                    gain_constructor, gain = _GAIN_BIRTH.get(), _gain_for_owner(self, declaration.qualified_name)
                    view, composite = None, None
                    if gain_constructor is not None:
                        from .model import RMSNorm, PackedAdaptiveTernaryScalar
                        from .basic_gain_layout import BasicRmsDeclaration
                        from .basic_gains import require_basic_gain
                        composite = (RMSNorm(gain.dimensions, eps=gain.eps) if type(gain) is BasicRmsDeclaration else
                            PackedAdaptiveTernaryScalar(gain.base, digits=gain.digits, digit_scale=gain.digit_scale))
                        original = require_basic_gain(composite)
                        view, owner = original[1], original[2][1]
                    elif table_constructor is not None:
                        if table is None: raise TypeError("Basic table constructor cannot invent an undeclared view")
                        if table.kind == "embedding":
                            from .model import PackedAdaptiveTernaryEmbedding
                            view = PackedAdaptiveTernaryEmbedding(table.entries, table.dimensions,
                                padding_idx=table.padding_index, scale=table.shared_scale, initial_level=table.initial_level)
                        else:
                            from .modalities import PackedTernaryTable
                            view = PackedTernaryTable(table.entries, table.dimensions, scale=table.shared_scale)
                        from .basic_tables import require_basic_table
                        owner = require_basic_table(view)[1]
                    elif constructor is None:
                        owner = BasicPackedOwner(declaration.layout, policy=self.policy,
                            owner_id=declaration.qualified_name, kernel_directory=self.kernel_directory,
                            birth_source=None if self._restoring else source,
                            _deferred_custody=source if self._restoring else None)
                    else:
                        if type(constructor) is not _BasicNativeLinearConstructor or constructor not in _LINEAR_BACKENDS:
                            raise TypeError("Basic construction refuses a foreign/configurable native backend")
                        constructor.require_scope(self)
                        from .model import PackedAdaptiveBitLinear
                        owner = PackedAdaptiveBitLinear(declaration.layout.columns, declaration.layout.rows,
                            bias=declaration.layout.bias, scale=declaration.shared_scale)
                        if type(owner) is not BasicPackedOwner:
                            raise RuntimeError("actual Basic constructor did not return its declared owned canonical representation")
                    self._owners[declaration.qualified_name] = owner
                    parent, name = places[declaration.qualified_name]
                    parent._modules[name] = owner
                    self._nodes[declaration.qualified_name] = owner
                    if table is not None:
                        if view is None:
                            from .basic_tables import create_basic_table_view
                            view = create_basic_table_view(self, table, owner)
                        path, _, leaf = table.module_name.rpartition(".")
                        container = self._nodes[path]
                        container._modules[leaf] = view
                        self._nodes[table.module_name] = view
                    if gain is not None:
                        if composite is None:
                            from .basic_gains import create_basic_gain_view
                            composite = create_basic_gain_view(self, gain, view)
                        path, _, leaf = gain.module_name.rpartition(".")
                        self._nodes[path]._modules[leaf] = composite
                        self._nodes[gain.module_name] = composite
                    self._source = None
            self.pager.bind_names((("", self._root),))
        finally:
            self._source = None
            _BIRTH.reset(token)
            self._busy = False
        if not self._restoring:
            self._publish_ready()

    def _construct_participant(self, source):
        require_basic_domain(self)._require_origin()
        if (_BIRTH.get() is not self or not self._busy or self._phase not in ("birthing", "deferred")
                or current_native_core_pager() is not self.pager
                or (type(source) is not BasicBirthSource or source not in _SOURCES) and
                    (type(source) is not _DeferredOwnerCustody or source not in _DEFERRED)):
            raise TypeError("Basic convolution participant has no actual current private construction scope")
        self._source = source
        declaration = source.declaration
        owner = BasicPackedOwner(declaration.layout, policy=self.policy, owner_id=declaration.qualified_name,
            kernel_directory=self.kernel_directory, birth_source=None if self._restoring else source,
            _deferred_custody=source if self._restoring else None)
        # This receipt is published ONLY after the real initializer returned,
        # not from a mutable phase/complete field in an allocation callback.
        _CONV_RETURNS[source] = owner
        return owner

    def _construct_memory_saved_owners(self,record):
        """Verified MSS guard -> actual empty namespace/deferred leaves."""
        from .basic_native_state import require_basic_restore_guard
        from .basic_substrate import (prepare_restored_basic_substrate,parse_basic_substrate_record,
            bind_restored_basic_substrate_owner,basic_substrate_module_root)
        require_basic_restore_guard(self._restore_guard,self)
        if self._busy or self._phase!="deferred":raise RuntimeError("Basic memory restore cannot reenter actual birth")
        declarations=parse_basic_substrate_record(record)
        self._busy=True;token=_BIRTH.set(self)
        try:
            memory=prepare_restored_basic_substrate(self,record,self._restore_guard)
            root=basic_substrate_module_root(memory)
            if "memory"in self._root._modules:raise BasicSourceIntegrityError("restored memory refuses another actual namespace")
            self._root._modules["memory"]=root
            memory._namespace_attached=True
            self._nodes.update({"memory"+("."+name if name else""):module for name,module in root.named_modules()})
            with self.pager.construction(from_checkpoint=True):
                for declaration in declarations:
                    source=_DeferredOwnerCustody(_RESTORE_KEY,self,declaration)
                    owner=self._construct_participant(source)
                    bind_restored_basic_substrate_owner(memory,declaration,source,owner,self._restore_guard)
                    self._owners[declaration.qualified_name]=owner;self._nodes[declaration.qualified_name]=owner
            self.pager.bind_names((("",self._root),))
            return memory
        finally:self._source=None;self._busy=False;_BIRTH.reset(token)

    def _construct_connected_memory_owners(self,collection):
        """Actual7 memory collection -> SAME deferred participant issuer.

        All cells remain unreadable until the original whole-source loader
        finishes. This is not learning-time append and never opens another
        journal/domain or guesses an owner from structural JSON.
        """
        from .basic_connected_factory import require_basic_connected_source
        from .basic_connected_memory import require_basic_connected_memory_collection
        require_basic_connected_source(self._restore_guard,self)
        require_basic_connected_memory_collection(collection,self)
        if self._busy or self._phase!="deferred"or not self._restoring:
            raise RuntimeError("Basic connected memory construction cannot reenter the actual deferred Root")
        by_name={declaration.qualified_name:declaration for declaration,_scale in self._declarations}
        declarations=collection.declarations
        if(type(declarations)is not tuple or len({item.qualified_name for item in declarations})!=len(declarations)
                or any(by_name.get(item.qualified_name)!=item for item in declarations)):
            raise TypeError("Basic connected memory collection changed its actual constructor-fixed allocated tiles")
        self._busy=True;token=_BIRTH.set(self)
        try:
            collection.install_namespaces()
            self._nodes.update(dict(self._root.named_modules()))
            with self.pager.construction(from_checkpoint=True):
                for expected in declarations:
                    name=expected.qualified_name;declaration=by_name[name]
                    if name in self._owners:raise BasicSourceIntegrityError("Basic connected memory refuses an existing canonical destination")
                    source=_DeferredOwnerCustody(_RESTORE_KEY,self,declaration)
                    owner=self._construct_participant(source)
                    collection.bind_owner(source,owner)
                    self._owners[name]=owner;self._nodes[name]=owner
                    self.pager.bind_names(((name,owner),))
            self._nodes.update(dict(self._root.named_modules()))
            self.pager.bind_names((("",self._root),))
            return collection
        finally:self._source=None;self._busy=False;_BIRTH.reset(token)

    def construct_planned_view(self,request):
        """One authentic queue request, one domain, no legacy allocations."""
        from .basic_brain_factory import require_basic_brain_plan
        info=_BRAIN_PLANS.get(self)
        if(info is None or _BIRTH.get()is not self or not self._busy or self._phase not in("birthing","deferred")
                or not any(request is item for item in info[0].requests)):
            raise TypeError("planned native view lacks its actual same-domain brain birth")
        require_basic_brain_plan(info[0])
        by_name={d.qualified_name:(d,scale)for d,scale in self._declarations}
        def source(name):
            d,scale=by_name[name]
            return _DeferredOwnerCustody(_RESTORE_KEY,self,d)if self._restoring else BasicBirthSource(_KEY,self,d,scale)
        d,kind=request.declaration,request.kind
        if kind=="linear":
            return self._construct_participant(source(d.qualified_name))
        if kind in("embedding","column-codebook","rms","scalar"):
            from .basic_gain_layout import gain_leaf
            from .basic_table_layout import validate_table_declaration
            from .basic_tables import create_basic_table_view
            leaf=gain_leaf(d)if kind in("rms","scalar")else d
            # This is the original privately captured child role, not a
            # value-equal DATA reconstruction after earlier callbacks.
            leaf=info[2][validate_table_declaration(leaf)[0]]
            name=validate_table_declaration(leaf)[0];item=source(name);owner=self._construct_participant(item);self._source=item
            view=create_basic_table_view(self,leaf,owner)
            if kind in("rms","scalar"):
                from .basic_gains import create_basic_gain_view
                view=create_basic_gain_view(self,d,view)
            return view
        if kind=="convolution":
            from .basic_convolution_layout import convolution_bias_declaration
            from .basic_tables import create_basic_table_view
            from .basic_table_layout import validate_table_declaration
            from .basic_convolutions import create_basic_convolution_view
            leaf=convolution_bias_declaration(d);weight=source(d.owner_name)
            if leaf is not None:leaf=info[2][validate_table_declaration(leaf)[0]]
            bias=None if leaf is None else source(validate_table_declaration(leaf)[0])
            _CONV_PENDING[self]=d,weight,bias
            owner=self._construct_participant(weight);bias_view=None
            if bias is not None:
                bias_owner=self._construct_participant(bias);self._source=bias
                bias_view=create_basic_table_view(self,leaf,bias_owner)
            self._source=weight
            try:return create_basic_convolution_view(self,d,owner,bias_view)
            finally:_CONV_PENDING.pop(self,None);_CONV_VIEW_ISSUED.pop(self,None)
        if kind in("cfc","ltc","router"):
            if kind=="cfc":
                from .basic_liquid_layout import cfc_owner_declarations
                names=tuple(item[0]for item in cfc_owner_declarations(d))
            elif kind=="ltc":
                from .basic_ltc_layout import ltc_owner_recipes
                names=tuple(item.qualified_name for item in ltc_owner_recipes(d))
            else:
                from .basic_router_layout import router_projection_recipes
                names=tuple(item.qualified_name for item in router_projection_recipes(d))
            items=tuple(source(name)for name in names)
            pending=_CFC_PENDING if kind=="cfc"else _LTC_PENDING if kind=="ltc"else _ROUTER_PENDING
            pending[self]=(d,items,[])if kind=="router"else(d,items)
            children=[];fences=[];originals=[]
            try:
                from .basic_packed_owner import _Fence
                for item in items:
                    owner=self._construct_participant(item);children.append(owner)
                    for previous,metadata,state,raw in originals:
                        if previous._metadata()!=metadata or previous._canonical_state is not state or previous._digests()!=raw:
                            raise BasicSourceIntegrityError("planned earlier child changed in later constructor callback")
                    fence=_Fence(tuple(value for _key,value in owner._canonical()));fence.enter();fences.append(fence)
                    originals.append((owner,owner._metadata(),owner._canonical_state,owner._digests()))
                self._source=items[0]
                if kind=="cfc":
                    from .basic_liquid import create_basic_cfc_view
                    return create_basic_cfc_view(self,d,*children)
                if kind=="ltc":
                    from .basic_ltc import create_basic_ltc_view
                    return create_basic_ltc_view(self,d,*children)
                from .basic_router import prepare_basic_router_birth,create_basic_router_view
                from .basic_router_activity import BasicRouterActivity
                birth=prepare_basic_router_birth(self,d,items);pending[self][2].append(birth)
                BasicRouterActivity.prepare(birth);return create_basic_router_view(birth)
            finally:
                for fence in reversed(fences):fence.close()
                pending.pop(self,None);_CFC_ISSUED.pop(self,None);_LTC_ISSUED.pop(self,None)
        raise TypeError("planned Basic view kind is not an implemented native operator")

    def _construct_brain(self):
        if self._busy or self._phase not in("birthing","deferred"):raise RuntimeError("full Basic construction cannot reenter")
        info=_BRAIN_PLANS[self];plan=info[0]
        from .basic_brain_factory import BasicBrainPlan,require_basic_brain_plan
        require_basic_brain_plan(plan)
        self._busy=True;token=_BIRTH.set(self)
        try:
            with self.pager.construction(from_checkpoint=self._restoring):roots=info[5](self)
            expected=("decoder","memory_bridge","idea_adapter","router","liquid","modalities")
            if type(roots)is not dict or tuple(roots)!=expected or len({id(module)for module in roots.values()})!=6:
                raise TypeError("full Basic builder must return six distinct actual roots in source order")
            self._root=torch.nn.Module();self._root_origin=self._root
            for name,module in roots.items():self._root.add_module(name,module)
            brain=info[1]()
            if brain is None:raise RuntimeError("actual Basic Brain retired during root construction")
            for name,module in roots.items():
                previous=brain.__dict__.get(name)
                if previous is not None and previous is not module:raise RuntimeError("Basic root installation refuses to overwrite another actual neural root")
                setattr(brain,name,module)
            self._nodes=dict(self._root.named_modules());self._owners={name:module for name,module in self._nodes.items()if type(module)is BasicPackedOwner}
            if type(plan)is not BasicBrainPlan:
                from .basic_connected_plan import require_basic_connected_plan
                require_basic_connected_plan(plan)
                if set(self._owners)!=set(plan.initial_owner_names):
                    raise BasicSourceIntegrityError("Basic connected real constructor differs from its exact initial owner queue")
                ordered=tuple((name,self._owners[name])for name in plan.initial_owner_names)
                self._owners.clear();self._owners.update(ordered)
            self.pager.bind_names((("",self._root),))
            require_basic_brain_plan(plan)
        finally:self._busy=False;self._source=None;_BIRTH.reset(token)
        if not self._restoring:self._publish_ready()

    def _construct_router(self):
        if self._busy or self._phase not in("birthing","deferred"):raise RuntimeError("plain router construction cannot reenter")
        from .spiking import AssociativeSpikingRouter
        from .basic_router import prepare_basic_router_birth,create_basic_router_view,require_basic_router_view
        from .basic_router_activity import BasicRouterActivity
        self._busy=True;token=_BIRTH.set(self)
        try:
            self._root=torch.nn.Module();self._root_origin,self._nodes=self._root,{"":self._root}
            declared={d.qualified_name:(d,scale)for d,scale in self._declarations}
            for d in _COMPONENT_ORIGINS[self][3]:
                parent=self._root;parts=[]
                for part in d.module_name.split("."):
                    parts.append(part)
                    if part not in parent._modules:parent.add_module(part,torch.nn.Module())
                    parent=parent._modules[part];self._nodes[".".join(parts)]=parent
            with self.pager.construction(from_checkpoint=self._restoring):
                for d in _COMPONENT_ORIGINS[self][3]:
                    sources=[]
                    for role in("input_projection","output_projection"):
                        declaration,scale=declared[d.module_name+"."+role]
                        sources.append(_DeferredOwnerCustody(_RESTORE_KEY,self,declaration)if self._restoring else BasicBirthSource(_KEY,self,declaration,scale))
                    frame=d,tuple(sources),[];_ROUTER_PENDING[self]=frame;self._source=sources[0]
                    if self._restoring:
                        for source in sources:self._construct_participant(source)
                        self._source=sources[0];birth=prepare_basic_router_birth(self,d,tuple(sources));frame[2].append(birth)
                        BasicRouterActivity.prepare(birth);view=create_basic_router_view(birth)
                    else:
                        view=AssociativeSpikingRouter(d.idea_dim,d.neurons,leak=d.leak,threshold=d.threshold,
                            learning_rate=d.learning_rate,tau_pre=d.tau_pre,tau_post=d.tau_post,
                            a_plus=d.a_plus,a_minus=d.a_minus,metaplasticity_rate=0.)
                    origin=require_basic_router_view(view)
                    for owner in(origin.input_owner,origin.output_owner):self._owners[owner.owner_id]=owner;self._nodes[owner.owner_id]=owner
                    for name,module in((d.module_name,view),(d.module_name+".population",view.population),
                            (d.module_name+".synapses",view.synapses),(d.module_name+".synapses.blocks",view.synapses.blocks)):
                        self._nodes[name]=module
                    path,_,leaf=d.module_name.rpartition(".");self._nodes[path]._modules[leaf]=view
                    self._source=None;_ROUTER_PENDING.pop(self,None)
            self.pager.bind_names((("",self._root),))
        finally:self._source=None;self._busy=False;_BIRTH.reset(token)
        if not self._restoring:self._publish_ready()

    def _construct_router_saved_blocks(self,declarations,parsed):
        from .basic_native_state import require_basic_restore_guard
        from .basic_router import require_basic_router_view,attach_restored_router_block
        from .basic_router_layout import router_block_recipe
        require_basic_restore_guard(self._restore_guard,self)
        if not self._restoring or self._phase!="deferred"or self._busy:raise RuntimeError("sparse restore has another actual domain phase")
        declared={d.qualified_name:d for d,_scale in declarations}
        wanted={router_block_recipe(d,key).qualified_name:(d,key)for d,keys in parsed for key in keys}
        self._busy=True;token=_BIRTH.set(self)
        try:
            with self.pager.construction(from_checkpoint=True):
                for name,(declaration,_scale)in((d.qualified_name,(d,scale))for d,scale in declarations):
                    if name not in wanted:continue
                    d,key=wanted[name];view=self._nodes[d.module_name];topology=require_basic_router_view(view).topology
                    source=_DeferredOwnerCustody(_RESTORE_KEY,self,declaration)
                    owner=self._construct_participant(source)
                    attach_restored_router_block(self,topology,key,owner,source)
                    self._owners[name]=owner;self._nodes[name]=owner
            self.pager.bind_names((("",self._root),))
        finally:self._busy=False;self._source=None;_BIRTH.reset(token)

    def _construct_cfc(self):
        if self._busy or self._phase not in("birthing","deferred"):raise RuntimeError("CfC construction cannot reenter")
        from .liquid import CfCCell
        from .basic_liquid import create_basic_cfc_view,require_basic_cfc
        self._busy=True;token=_BIRTH.set(self)
        try:
            self._root=torch.nn.Module();self._root_origin,self._nodes=self._root,{"":self._root}
            for declaration,_scale in self._declarations:
                parent=self._root;parts=[]
                for part in declaration.qualified_name.split("."):
                    parts.append(part)
                    if part not in parent._modules:parent.add_module(part,torch.nn.Module())
                    parent=parent._modules[part];self._nodes[".".join(parts)]=parent
            declared={d.qualified_name:(d,scale)for d,scale in self._declarations}
            with self.pager.construction(from_checkpoint=self._restoring):
                for d in _COMPONENT_ORIGINS[self][3]:
                    sources=[]
                    for name in(d.module_name+"."+role for role in("candidate","gate","time_constant")):
                        declaration,scale=declared[name]
                        sources.append(_DeferredOwnerCustody(_RESTORE_KEY,self,declaration)if self._restoring else BasicBirthSource(_KEY,self,declaration,scale))
                    _CFC_PENDING[self]=d,tuple(sources);self._source=sources[0]
                    if self._restoring:
                        children=tuple(self._construct_participant(source)for source in sources);self._source=sources[0]
                        view=create_basic_cfc_view(self,d,*children)
                    else:view=CfCCell(d.input_size,d.hidden_size)
                    original=require_basic_cfc(view)
                    for child in original[1]:self._owners[child.owner_id]=child;self._nodes[child.owner_id]=child
                    path,_,leaf=d.module_name.rpartition(".");self._nodes[path]._modules[leaf]=view;self._nodes[d.module_name]=view
                    _CFC_PENDING.pop(self,None);_CFC_ISSUED.pop(self,None);self._source=None
            self.pager.bind_names((("",self._root),))
        finally:self._busy=False;self._source=None;_BIRTH.reset(token)
        if not self._restoring:self._publish_ready()

    def _construct_ltc(self):
        if self._busy or self._phase not in ("birthing", "deferred"):
            raise RuntimeError("LTC construction cannot reenter")
        from .liquid import LTCCell
        from .basic_ltc import create_basic_ltc_view, require_basic_ltc
        from .basic_ltc_layout import LTC_CHILDREN
        self._busy = True; token = _BIRTH.set(self)
        try:
            self._root = torch.nn.Module(); self._root_origin, self._nodes = self._root, {"": self._root}
            for declaration, _scale in self._declarations:
                parent, parts = self._root, []
                for part in declaration.qualified_name.split("."):
                    parts.append(part)
                    if part not in parent._modules: parent.add_module(part, torch.nn.Module())
                    parent = parent._modules[part]; self._nodes[".".join(parts)] = parent
            declared = {declaration.qualified_name: (declaration, scale) for declaration, scale in self._declarations}
            with self.pager.construction(from_checkpoint=self._restoring):
                for declaration in _COMPONENT_ORIGINS[self][3]:
                    sources = []
                    for name in (declaration.module_name + "." + role for role in LTC_CHILDREN):
                        item, scale = declared[name]
                        sources.append(_DeferredOwnerCustody(_RESTORE_KEY, self, item) if self._restoring
                            else BasicBirthSource(_KEY, self, item, scale))
                    _LTC_PENDING[self] = declaration, tuple(sources); self._source = sources[0]
                    if self._restoring:
                        children = tuple(self._construct_participant(source) for source in sources)
                        self._source = sources[0]; view = create_basic_ltc_view(self, declaration, *children)
                    else: view = LTCCell(declaration.input_size, declaration.hidden_size, solver_steps=declaration.solver_steps)
                    for child in require_basic_ltc(view)[1]:
                        self._owners[child.owner_id] = child; self._nodes[child.owner_id] = child
                    path, _, leaf = declaration.module_name.rpartition(".")
                    self._nodes[path]._modules[leaf] = view; self._nodes[declaration.module_name] = view
                    _LTC_PENDING.pop(self, None); _LTC_ISSUED.pop(self, None); self._source = None
            self.pager.bind_names((("", self._root),))
        finally:
            self._busy = False; self._source = None; _BIRTH.reset(token)
        if not self._restoring: self._publish_ready()

    def _construct_convolutions(self):
        if self._busy or self._phase not in ("birthing", "deferred"): raise RuntimeError("Basic convolution construction cannot reenter")
        from .basic_convolutions import create_basic_convolution_view, require_basic_convolution
        from .basic_tables import create_basic_table_view
        from . import model as native
        types = (native.PackedAdaptiveBitConv1d, native.PackedAdaptiveBitConv2d, native.PackedAdaptiveBitConv3d,
            native.PackedAdaptiveBitConvTranspose1d, native.PackedAdaptiveBitConvTranspose2d, native.PackedAdaptiveBitConvTranspose3d)
        self._busy = True; token = _BIRTH.set(self)
        try:
            self._root = torch.nn.Module(); self._root_origin, self._nodes = self._root, {"": self._root}
            for declaration, _scale in self._declarations:
                parent, pieces = self._root, []
                for part in declaration.qualified_name.split("."):
                    pieces.append(part)
                    if part not in parent._modules: parent.add_module(part, torch.nn.Module())
                    parent = parent._modules[part]; self._nodes[".".join(pieces)] = parent
            declarations = {declaration.qualified_name: (declaration, scale) for declaration, scale in self._declarations}
            def source(name):
                declaration, scale = declarations[name]
                return (_DeferredOwnerCustody(_RESTORE_KEY, self, declaration) if self._restoring else
                    BasicBirthSource(_KEY, self, declaration, scale))
            with self.pager.construction(from_checkpoint=self._restoring):
                for declaration in _COMPONENT_ORIGINS[self][4]:
                    weight_source = source(declaration.owner_name)
                    bias_source = None if not declaration.bias else source(declaration.bias_owner_name)
                    _CONV_PENDING[self] = declaration, weight_source, bias_source
                    self._source = weight_source
                    if self._restoring:
                        weight = self._construct_participant(weight_source)
                        bias = None
                        if bias_source is not None:
                            bias_owner = self._construct_participant(bias_source)
                            bias = create_basic_table_view(self, _table_for_owner(self, bias_owner.owner_id), bias_owner)
                        self._source = weight_source
                        view = create_basic_convolution_view(self, declaration, weight, bias)
                    else:
                        constructor = _CONV_BIRTH.get()
                        if type(constructor) is not _BasicNativeConvolutionConstructor or constructor not in _CONV_BACKENDS:
                            raise TypeError("Basic convolution needs its actual native constructor issuer")
                        kind = types[declaration.dimensions - 1 + (3 if declaration.transposed else 0)]
                        kwargs = dict(stride=declaration.stride, padding=declaration.padding, dilation=declaration.dilation,
                            groups=declaration.groups, bias=declaration.bias, scale=declaration.shared_scale, padding_mode=declaration.padding_mode)
                        if declaration.transposed: kwargs["output_padding"] = declaration.output_padding
                        view = kind(declaration.in_channels, declaration.out_channels, declaration.kernel_size, **kwargs)
                    original = require_basic_convolution(view)
                    self._owners[declaration.owner_name] = original.owner
                    self._nodes[declaration.owner_name] = original.owner
                    if original.bias is not None:
                        leaf = original.bias_origin[0]
                        self._owners[declaration.bias_owner_name] = original.bias_origin[1]
                        self._nodes[leaf.module_name] = original.bias
                        self._nodes[declaration.bias_owner_name] = original.bias_origin[1]
                    path, _, name = declaration.module_name.rpartition(".")
                    self._nodes[path]._modules[name] = view; self._nodes[declaration.module_name] = view
                    self._source = None; _CONV_PENDING.pop(self, None); _CONV_VIEW_ISSUED.pop(self, None)
            self.pager.bind_names((("", self._root),))
        finally: self._source = None; self._busy = False; _BIRTH.reset(token)
        if not self._restoring: self._publish_ready()

    def _publish_ready(self):
        self._phase = "ready"
        self.require_ready()
        for owner in self._owners.values():
            previous = _OWNER_DOMAINS.get(owner)
            if previous not in (None, self):
                raise BasicSourceIntegrityError("Basic actual owner already belongs to another live domain")
            _OWNER_DOMAINS[owner] = self

    def _inventory(self):
        self._require_exclusive_pager()
        if _COMPONENT_ORIGINS.get(self,(None,))[0]=="brain-v1":
            from .basic_brain_factory import require_basic_brain_forest
            require_basic_brain_forest(self)
            nodes=dict(self._root.named_modules())
            if self._connected_rng_bank is not None:
                from .basic_connected_growth import basic_connected_growth_pending_owners
                pending=dict(basic_connected_growth_pending_owners(self))
            else:
                from .basic_brain_growth import basic_brain_growth_pending_owners
                pending=dict(basic_brain_growth_pending_owners(self))
            if any(nodes.get(name)is not module and pending.get(name)is not module for name,module in self._nodes.items()):
                raise BasicSourceIntegrityError("Basic actual six-root namespace changed")
            actual={name:module for name,module in nodes.items()if type(module)is BasicPackedOwner}
            if(any(self._owners.get(name)is not owner for name,owner in actual.items())
                    or any(actual.get(name)is not owner and pending.get(name)is not owner for name,owner in self._owners.items())
                    or not set(self._owners.values())<=set(self.pager._owners)
                    or not set(self.pager._owners)<=set(self._owners.values())|set(pending.values())):
                raise BasicSourceIntegrityError("Basic forest lost its complete canonical/pager closure")
            for declaration,_scale in self._declarations:
                owner=actual.get(declaration.qualified_name)
                if(owner is None or owner.layout is not declaration.layout or owner._policy is not self.policy
                        or owner._pager is not self.pager or owner.owner_id!=declaration.qualified_name):
                    raise BasicSourceIntegrityError("Basic actual forest lost an original exact canonical owner")
            return tuple(self._owners.items())
        if self._root is not self._root_origin:
            raise BasicSourceIntegrityError("Basic component lost its original actual module root")
        component=_COMPONENT_ORIGINS.get(self)
        controls={};dynamic={}
        from .basic_substrate import basic_substrate_for_domain,basic_substrate_module_root,basic_substrate_owners
        memory=basic_substrate_for_domain(self)
        if memory is not None:
            basic_substrate_module_root(memory)
            dynamic.update(dict(basic_substrate_owners(self)))
        if component is not None and component[0]=="router-v1":
            from .basic_router import require_basic_router_view
            for declaration in component[3]:
                view=self._nodes.get(declaration.module_name);origin=require_basic_router_view(view)
                if origin.declaration is not declaration:raise BasicSourceIntegrityError("plain router changed original declaration")
                controls[id(view)]=declaration.module_name
                controls[id(view.population)]=declaration.module_name+".population"
                controls[id(view.synapses)]=declaration.module_name+".synapses"
                controls[id(view.synapses.blocks)]=declaration.module_name+".synapses.blocks"
                dynamic.update({owner.owner_id:owner for _key,owner in origin.topology.ordered()})
        actual, seen, stack = {}, set(), [("", self._root)]
        while stack:
            name, module = stack.pop()
            if id(module) in seen or self._nodes.get(name) is not module:
                raise BasicSourceIntegrityError("Basic component has a cycle/alias/replaced namespace module")
            seen.add(id(module))
            if type(module) is BasicPackedOwner:
                actual[name] = module
            elif id(module)in controls:
                if controls[id(module)]!=name:raise BasicSourceIntegrityError("plain router control module changed its exact path")
            elif type(module) is not torch.nn.Module:
                from .basic_tables import require_basic_table
                from .basic_gains import BasicRMSNorm, BasicPackedScalar, require_basic_gain
                from .basic_convolutions import BASIC_CONVOLUTION_TYPES, require_basic_convolution
                from .basic_liquid import BasicCfCCell,require_basic_cfc
                from .basic_ltc import BasicLTCCell, require_basic_ltc
                if type(module) is BasicLTCCell:
                    origin = require_basic_ltc(module); component = _COMPONENT_ORIGINS[self]
                    if (component[0] != "ltc-v1" or not any(origin[0] is declaration for declaration in component[3])
                            or name != origin[0].module_name):
                        raise BasicSourceIntegrityError("Basic LTC has another actual factory/role path")
                elif type(module) is BasicCfCCell:
                    origin=require_basic_cfc(module);component=_COMPONENT_ORIGINS[self]
                    if(component[0]!="cfc-v1"or not any(origin[0]is d for d in component[3])or name!=origin[0].module_name):
                        raise BasicSourceIntegrityError("Basic CfC has another actual factory/role path")
                elif type(module) in BASIC_CONVOLUTION_TYPES:
                    origin = require_basic_convolution(module)
                    if (name != origin.declaration.module_name or self._owners.get(origin.declaration.owner_name) is not origin.owner
                            or origin.bias_origin is not None and self._owners.get(origin.declaration.bias_owner_name) is not origin.bias_origin[1]):
                        raise BasicSourceIntegrityError("Basic component has a foreign convolution weight/bias role")
                elif type(module) in (BasicRMSNorm, BasicPackedScalar):
                    origin = require_basic_gain(module)
                    if (_gain_for_owner(self, origin[2][7]) is not origin[0] or name != origin[0].module_name
                            or self._nodes.get(origin[2][0].module_name) is not origin[1]):
                        raise BasicSourceIntegrityError("Basic component has a foreign/rebound RMS/scalar composite")
                else:
                    origin = require_basic_table(module)
                    if (_table_for_owner(self, origin[7]) is not origin[0] or name != origin[0].module_name
                            or self._owners.get(origin[7]) is not origin[1]):
                        raise BasicSourceIntegrityError("Basic component has a foreign or rebound actual table view")
            elif module._buffers or module._parameters:
                raise BasicSourceIntegrityError("Basic component contains undeclared learned/control buffers")
            for key, child in module._modules.items():
                stack.append((key if not name else name + "." + key, child))
        if len(seen) != len(self._nodes):
            raise BasicSourceIntegrityError("Basic component original module namespace is incomplete")
        if actual != self._owners or set(actual) != {declaration.qualified_name for declaration, _scale in self._declarations}|set(dynamic):
            raise BasicSourceIntegrityError("Basic actual module/owner inventory differs from its declaration")
        if set(self.pager._owners) != set(actual.values()):
            raise BasicSourceIntegrityError("Basic complete component does not exclusively own its actual pager inventory")
        for declaration, _scale in self._declarations:
            owner = actual[declaration.qualified_name]
            registry = self.pager._owners.get(owner)
            if (owner._policy is not self.policy or owner._pager is not self.pager or owner._native_core_pager is not self.pager
                    or owner.layout is not declaration.layout or owner.owner_id != declaration.qualified_name
                    or owner._kernel_directory != self.kernel_directory
                    or registry is None or registry.name != declaration.qualified_name):
                raise BasicSourceIntegrityError("Basic owner lost its actual domain/pager/layout/qualified binding")
        for name,owner in dynamic.items():
            registered=self.pager._owners.get(owner)
            if(owner._policy is not self.policy or owner._pager is not self.pager or owner._native_core_pager is not self.pager
                    or registered is None or registered.name!=name or owner not in self._children):
                raise BasicSourceIntegrityError("plain recurrent tile lost its actual policy/pager/family owner")
        component = _COMPONENT_ORIGINS.get(self)
        if component is not None and component[0] == "ltc-v1":
            from .basic_ltc import require_basic_ltc, ltc_activity_records
            if any(require_basic_ltc(self._nodes.get(declaration.module_name))[0] is not declaration for declaration in component[3]):
                raise BasicSourceIntegrityError("LTC component omits an actual original composite")
            ltc_activity_records(self)
        if component is not None and component[0]=="cfc-v1":
            from .basic_liquid import require_basic_cfc,cfc_activity_records
            if any(require_basic_cfc(self._nodes.get(d.module_name))[0]is not d for d in component[3]):
                raise BasicSourceIntegrityError("CfC component omits an actual original composite")
            cfc_activity_records(self)
        if component is not None and component[0] in ("tables-v1", "gains-v1", "convolutions-v1"):
            from .basic_tables import require_basic_table
            for declaration in component[3]:
                origin = require_basic_table(self._nodes.get(declaration.module_name))
                if origin[0] is not declaration or self._owners.get(origin[7]) is not origin[1]:
                    raise BasicSourceIntegrityError("Basic complete table component omits its actual original privately issued view")
            if component[0] == "gains-v1":
                from .basic_gains import require_basic_gain
                for declaration in component[4]:
                    if require_basic_gain(self._nodes.get(declaration.module_name))[0] is not declaration:
                        raise BasicSourceIntegrityError("Basic complete gain component omits its original fixed control semantics")
            if component[0] == "convolutions-v1":
                from .basic_convolutions import require_basic_convolution
                for declaration in component[4]:
                    if require_basic_convolution(self._nodes.get(declaration.module_name)).declaration is not declaration:
                        raise BasicSourceIntegrityError("Basic convolution omits its actual original geometry/two-owner composite")
        return tuple(self._owners.items())

    def require_ready(self):
        require_basic_domain(self)
        require_basic_host_ready(self)
        if self._phase != "ready" or self._busy or threading.get_ident() != self._thread:
            raise RuntimeError("Basic component is not its original ready same-thread domain")
        from .basic_liquid import cfc_domain_cleanup_entry
        cfc_domain_cleanup_entry(self)
        from .basic_ltc import ltc_domain_cleanup_entry
        ltc_domain_cleanup_entry(self)
        self._inventory()
        self._require_rng()
        return self

    def checkpoint_source(self):
        from .basic_native_state import BasicComponentCheckpointSource
        self.require_ready()
        return BasicComponentCheckpointSource.prepare(self)

    def adopt_cfc_activity(self,view,output):
        """Retain an actual returned state as DATA, not a learning/Root fate."""
        from .basic_liquid import adopt_cfc_activity
        from .basic_preview import require_basic_preview_write
        require_basic_preview_write(self)
        return adopt_cfc_activity(self,view,output)

    def cfc_activity(self,view):
        from .basic_liquid import require_basic_cfc,cfc_activity_records
        self.require_ready();declaration=require_basic_cfc(view)[0]
        if self._nodes.get(declaration.module_name)is not view:raise TypeError("CfC activity has another original view")
        return next((value for _entry,d,value,_binding,_sha in cfc_activity_records(self)if d is declaration),None)

    def discard_cfc_activity(self):
        from .basic_preview import require_basic_preview_write
        require_basic_preview_write(self)
        self.require_ready()
        from .basic_liquid import clear_cfc_activity
        clear_cfc_activity(self)

    def adopt_ltc_activity(self, view, output):
        """Retain only actual returned LTC state DATA, not execution authority."""
        from .basic_ltc import adopt_ltc_activity
        from .basic_preview import require_basic_preview_write
        require_basic_preview_write(self)
        return adopt_ltc_activity(self, view, output)

    def ltc_activity(self, view):
        from .basic_ltc import require_basic_ltc, ltc_activity_records
        self.require_ready(); declaration = require_basic_ltc(view)[0]
        if self._nodes.get(declaration.module_name) is not view:
            raise TypeError("LTC activity has another original actual view")
        return next((value for _entry, item, value, _binding, _sha in ltc_activity_records(self) if item is declaration), None)

    def discard_ltc_activity(self):
        from .basic_preview import require_basic_preview_write
        require_basic_preview_write(self)
        self.require_ready()
        from .basic_ltc import clear_ltc_activity
        clear_ltc_activity(self)

    def bind_working_pager(self, pager):
        """Bind an actual same-policy activity owner, never a saved flag."""
        from .working_attention_paging import WorkingAttentionPager
        self.require_ready()
        if type(pager) is not WorkingAttentionPager or pager.resource_policy is not self.policy or pager._closed:
            raise ValueError("Basic learning requires its actual same-policy working activity pager")
        if self._working_pager not in (None, pager):
            raise RuntimeError("Basic activity pager cannot replace a live original binding")
        self._working_pager = pager

    def close(self):
        if self._phase == "closed": return
        if (self._busy or self._drawing or self._phase in ("preparing", "birthing", "deferred")
                or self._batch_snapshot is not None or self._learning_step is not None
                or self._namespace is not None or threading.get_ident() != self._thread):
            raise RuntimeError("Basic domain cannot close/reenter an active birth/checkpoint")
        if self._connected_rng_bank is not None:
            from .basic_connected_brain import retry_basic_connected_host_fences
            from .basic_connected_factory import retry_basic_connected_source_fence
            retry_basic_connected_host_fences(basic_brain_binding(self)[0],self)
            retry_basic_connected_source_fence(self)
        if _COMPONENT_ORIGINS.get(self,(None,))[0]=="brain-v1":
            from .basic_brain_factory import require_basic_brain_control_quiescence
            require_basic_brain_control_quiescence(self)
        from .basic_liquid import cfc_domain_cleanup_entry
        cfc_domain_cleanup_entry(self)
        from .basic_ltc import ltc_domain_cleanup_entry
        ltc_domain_cleanup_entry(self)
        from .basic_preview import basic_preview_domain_cleanup_entry
        basic_preview_domain_cleanup_entry(self)
        from .basic_overlay import basic_overlay_domain_cleanup_entry
        basic_overlay_domain_cleanup_entry(self)
        # Refuse a child callback BEFORE touching snapshot/domain phases.
        # A quiescent retained Source is intentionally allowed: its original
        # close/retry still owns unwound cleanup, including lost-return ACKs.
        from . import basic_packed_owner as packed
        from . import basic_tables as tables, basic_gains as gains, basic_convolutions as convolutions
        from .basic_substrate import BasicMemoryReadSource,require_basic_substrate_read
        from . import basic_ltc as ltc
        from .basic_group_update import BasicGroupUpdate, _ISSUED as updates
        for owner in self._children:
            with owner._claim_lock:
                if owner._closing_call or owner._releasing_outputs or owner._phase == "loading":
                    raise RuntimeError("Basic domain cannot close inside an active child operation/callback")
                source = owner._active_source
                if source is not None:
                    if type(source) is packed.BasicReadSource and source in packed._SOURCES:
                        flags = (source._preparing, source._admitting, source._computing, source._closing_call)
                    elif type(source) is tables.BasicTableReadSource and source in tables._READS:
                        flags = (source._preparing, source._admitting, source._computing, source._closing)
                    elif type(source) is gains.BasicGainReadSource and source in gains._READS:
                        flags = (source._busy, source._closing)
                    elif type(source) is convolutions.BasicConvolutionReadSource and source in convolutions._READS:
                        flags = (source._busy, source._closing)
                    elif type(source)is BasicMemoryReadSource:
                        require_basic_substrate_read(source,owner)
                        flags=(source._preparing,source._admitting,source._computing,source._closing_call)
                    elif type(source) is ltc._CoefficientRead and source in ltc._READS:
                        flags = (source._busy, source._closing)
                    else:
                        raise RuntimeError("Basic domain refuses a foreign child cleanup Source")
                    if any(flags) or source._thread != threading.get_ident():
                        raise RuntimeError("Basic domain cannot close inside an active child Source callback")
                update = owner._active_update
                if update is not None and (type(update) is not BasicGroupUpdate or update not in updates or update._busy):
                    raise RuntimeError("Basic domain cannot close inside an active/foreign child update")
                load = owner._load_source
                if load is not None:
                    if type(load)is packed._BasicBoundedLoad and load in packed._LOADS:
                        if load.busy:raise RuntimeError("Basic domain cannot close inside an active child load")
                    else:
                        from .basic_connected_load import require_basic_connected_load
                        require_basic_connected_load(load,owner)
        if self._connected_rng_bank is not None:
            from .basic_connected_rng import basic_connected_rng_cleanup_entry
            basic_connected_rng_cleanup_entry(self)
            from .basic_connected_activity import basic_connected_activity_cleanup_entry
            basic_connected_activity_cleanup_entry(self)
        if self._snapshot is not None: self._snapshot.close()
        self._busy = True
        self._phase = "closing"  # BEFORE the first fallible child retirement.
        try:
            if _COMPONENT_ORIGINS.get(self,(None,))[0]=="brain-v1":
                from .basic_host_phase import withdraw_basic_host_references
                withdraw_basic_host_references(basic_brain_binding(self)[0],self)
                if self._connected_rng_bank is not None:
                    from .basic_connected_activity import withdraw_basic_connected_activity
                    withdraw_basic_connected_activity(self)
                from .basic_brain_factory import retire_basic_brain_controls
                retire_basic_brain_controls(self)
            from .basic_substrate import basic_substrate_for_domain,prepare_basic_substrate_close,retire_basic_substrate_metadata
            from .basic_overlay import retire_basic_overlay_sources
            retire_basic_overlay_sources(self)
            memory=basic_substrate_for_domain(self)
            collection=None
            if self._connected_rng_bank is not None:
                from .basic_connected_memory import basic_connected_memory_collection
                collection=basic_connected_memory_collection(self)
            if collection is not None:collection.prepare_close()
            elif memory is not None:prepare_basic_substrate_close(memory,self)
            from .basic_preview import retire_basic_preview_producers
            retire_basic_preview_producers(self)
            for activity in reversed(_ROUTER_ACTIVITIES.get(self,())):activity.close()
            from .basic_router_activity import close_basic_router_state_views
            close_basic_router_state_views(self)
            from .basic_liquid import clear_cfc_activity
            clear_cfc_activity(self)
            from .basic_ltc import clear_ltc_activity
            clear_ltc_activity(self)
            if self._restore_guard is not None:
                self._restore_guard.close()
                self._restore_guard = None
            for owner in reversed(self._children):
                if owner.__dict__.get("_basic_restore_owner") is self:
                    with owner._claim_lock:
                        if owner._phase != "domain-restore": raise RuntimeError("Basic restore disposal refuses a foreign phase")
                        owner.__dict__.pop("_basic_restore_owner")
                        owner._phase = "idle"
                # A child may already have retired bytes and only await its
                # close ACK. Its explicit close continuation owns that phase;
                # generic read/output cleanup deliberately refuses it.
                if owner._phase != "closing": owner.retry_cleanup()
                owner.close()
                if _OWNER_DOMAINS.get(owner) is self: _OWNER_DOMAINS.pop(owner, None)
            if self._connected_rng_bank is not None:
                from .basic_connected_activity import retire_basic_connected_activity
                retire_basic_connected_activity(self)
            if collection is not None:collection.retire_metadata()
            elif memory is not None:retire_basic_substrate_metadata(memory,self)
            if _COMPONENT_ORIGINS.get(self,(None,))[0]=="brain-v1":
                from .basic_brain_growth import retire_basic_brain_growth
                retire_basic_brain_growth(self)
                from .basic_origin import retire_basic_birth
                retire_basic_birth(self)
                from .basic_brain_factory import retire_basic_brain_forest
                retire_basic_brain_forest(self)
            if self._connected_rng_bank is not None:
                from .basic_connected_rng import retire_basic_connected_rng
                retire_basic_connected_rng(self)
            self._root, self._owners = None, {}
            self._root_origin, self._nodes, self._children = None, {}, []
            self._source, self._generator, self._expected_rng, self._before_rng = None, None, None, None
            _CONV_PENDING.pop(self, None); _CONV_STAMPS.pop(self, None); _CONV_VIEW_ISSUED.pop(self, None)
            _CFC_PENDING.pop(self,None);_CFC_ISSUED.pop(self,None)
            _LTC_PENDING.pop(self, None); _LTC_ISSUED.pop(self, None)
            _GENERATORS.pop(self, None)
            if self._lease is not None:
                self._lease.release()
                self._lease = None
            if self in _BRAIN_BINDINGS:_BRAIN_DOMAIN_CLOSED.add(self)
            self._phase = "closed"
            _CUSTODY.discard(self)
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False

    def retry_cleanup(self): self.close()


__all__ = ["BasicMatrixDeclaration", "BasicNativeDomain", "BasicBirthSource", "COVERAGE", "require_basic_component"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
