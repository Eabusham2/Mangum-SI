"""Actual ordinary connected-graph constructors in ONE deferred Basic domain.

This is a separate private plan, not a counterfeit six-root plan/registry
entry. Reusing the source-fixed argument validators does not allocate any
legacy owner: every learned request is consumed by the same domain's exact
Basic primitive constructor. Parent weights are loaded from original FDs.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
import hashlib
import json
import math
import re
import struct
import threading
from types import MethodType
from typing import NamedTuple
import weakref

from .basic_connected_layout import parse_owner,recall_owner,exchange_owners,modality_selector_owner
from .basic_brain_factory import (BasicBrainRequest,BasicBrainOwnerRecipe,BasicBrainBufferSpec,
    _BasicBrainConstructor,_config_stamp)
from .basic_native_factory import BasicMatrixDeclaration
from .basic_packed_owner import BasicSourceIntegrityError

_KEY=object()
_PLANS,_ORIGINS=weakref.WeakSet(),weakref.WeakKeyDictionary()
_BACKENDS,_BACKEND_ORIGINS,_CURSORS=weakref.WeakSet(),weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_BUILD=ContextVar("omni_actual_basic_connected_constructor",default=None)
_PENDING,_FORESTS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_SEALED_PLANS=weakref.WeakSet()
_PRIVATE_FORESTS=weakref.WeakKeyDictionary()


def _canonical(value):return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def _source(value,domain=None):
    from .basic_connected_factory import require_basic_connected_source
    return require_basic_connected_source(value,domain)


def _prefix_request(value,prefix,declarations):
    declaration=value.declaration
    if value.kind=="linear":declaration=declarations[prefix+declaration.qualified_name]
    elif value.kind=="convolution":declaration=replace(declaration,module_name=prefix+declaration.module_name)
    else:declaration=declaration._replace(module_name=prefix+declaration.module_name)
    return BasicBrainRequest(prefix+value.module_path,value.kind,declaration,value.initial_level)


class _Node(NamedTuple):
    source:object
    ancestry:tuple
    prefix:str
    identity:object
    config:object
    children:tuple
    original_requests:tuple
    extra_requests:tuple
    experts:int
    growth_plan:object
    born_experts:int
    nap_layout:tuple


class _RegionalRoots(NamedTuple):
    """Actual unpublished roots consumed by the genuine NativeRegion ctor.

    This is not a LoadedConnectedRegions runtime/memory/persistence view.
    The two real modules are already retained on the same constructor actor.
    """
    decoder:object
    modalities:object


def _linear(owner):
    return BasicBrainRequest(owner.name,"linear",BasicMatrixDeclaration(owner.name,owner.layout,
        struct.unpack("<e",struct.pack("<H",owner.scale_bits))[0]),owner.initial_level)


def _methods():
    import torch
    from .connected_regions import NativeRegion,ConnectedOmniDecoder,ConnectedModalityHub,RegionExchange
    from .model import TernaryExpert,OmniDecoder
    from .nap_memory import NapLowRankExpert,NapMemoryLevel
    return (tuple((kind,kind.__new__,kind.__init__)for kind in(NativeRegion,ConnectedOmniDecoder,ConnectedModalityHub,RegionExchange,TernaryExpert,NapLowRankExpert,NapMemoryLevel)),
        NativeRegion._initialize_original_owners,OmniDecoder._initialize_decoder_source,torch.nn.Module.eval,torch.nn.Module.train,
        _BasicBrainConstructor.construct,_BasicBrainConstructor._table_request,_BasicBrainConstructor.construct_column_table,
        _BasicBrainConstructor.construct_temporal,_BasicBrainConstructor.construct_router,
        BasicConnectedPlan.build_roots,_build_roots,_build_region)


class BasicConnectedPlan:
    def __init__(self,key,source):
        if key is not _KEY:raise TypeError("Basic connected plans have no serialized/public issuer")
        _source(source)
        from .basic_brain_factory import build_basic_brain_plan
        from .basic_brain_growth_layout import basic_growth_entry_recipe,BasicBrainGrowthEntry
        from .connected_regions import RegionIdentity
        from .config import OmniConfig
        self.source,self.config,self.descriptor=source,source.config,source.descriptor
        self.thread=threading.get_ident();self.declarations={}
        parsed=tuple(parse_owner(item)for item in source.owner_layouts())
        for item in parsed:self.declarations[item.name]=BasicMatrixDeclaration(item.name,item.layout,struct.unpack("<e",struct.pack("<H",item.scale_bits))[0])
        born={}
        for value in self.descriptor["owners"]:
            match=re.fullmatch(r"((?:decoder\.regions\.(?:0|[1-9][0-9]*)\.)+)decoder\.(blocks|experts)\.(0|[1-9][0-9]*)\..+",value["name"])
            if match is not None:
                born.setdefault(match[1],{}).setdefault(match[2],set()).add(int(match[3]))
            match=re.fullmatch(r"((?:decoder\.regions\.(?:0|[1-9][0-9]*)\.)+)decoder\.expert_prototypes\.(0|[1-9][0-9]*)",value["name"])
            if match is not None:born.setdefault(match[1],{}).setdefault("prototypes",set()).add(int(match[2]))
        queue,buffers=[],[]
        def original_request(value,prefix):
            actual=_prefix_request(value,prefix,self.declarations)
            queue.append((actual,value));return actual
        def direct(value):
            actual=_linear(value)
            # Validation local names remain source-fixed, not suffix grants.
            queue.append((actual,actual));return actual
        def node(parent,ancestry,prefix,identity,layout=None):
            metadata=parent.metadata_tree[ancestry]
            data=dict(metadata["config"]);data["native_architecture"]=None
            if layout is not None:
                if type(layout)is not dict or type(layout.get("layers"))is not int or type(layout.get("experts"))is not int:
                    raise ValueError("Basic current connected layout omitted an actual regional frontier")
                data["n_layers"]=layout["layers"]
            config=OmniConfig.from_dict(data)
            if type(config.n_layers)is not int or not 1<=config.n_layers<=len(parent.owners):
                raise ValueError("Basic retained constructor layer loop exceeds its actual current owner DATA")
            # Current source HEAD, not the historical descendant Root, binds
            # the actual current per-neuron geometry after admitted growth.
            projection=self.declarations.get(prefix+"router.input_projection")
            if projection is None:raise ValueError("Basic retained region lost its actual router projection")
            config.router_neurons=projection.layout.rows
            descriptor=metadata["config"]["native_architecture"]
            children=[];own=[];extras=[];count=0
            if descriptor["formatVersion"]==7:
                saved=metadata["connected_regions"];current=layout.get("nested")if layout is not None else metadata.get("connected_layout")
                if(type(current)is not dict or current.get("format")!="omni-connected-layout"or current.get("formatVersion")!=1
                        or type(current.get("regions"))is not list or len(current["regions"])!=len(saved["regions"])):
                    raise ValueError("Basic retained nested graph lost its actual current layout")
                for index,(declaration,frontier)in enumerate(zip(saved["regions"],current["regions"])):
                    if frontier.get("regionId")!=declaration["regionId"]:raise ValueError("Basic current nested region was reordered")
                    child=node(parent,ancestry+(index,),prefix+"decoder.regions."+str(index)+".",
                        RegionIdentity(declaration["regionId"],declaration["parentId"],declaration["generationSha256"]),frontier)
                    children.append(child)
                for item in exchange_owners(tuple(value.config.d_model for value in children)):
                    direct(item._replace(name=prefix+item.name))
                selector=modality_selector_owner({"dModel":config.d_model,"regions":len(children)})
                direct(selector._replace(name=prefix+selector.name))
                # Only the actual local six-root integration constructors run;
                # no aggregate solo decoder/media recipe is enumerated.
                own.extend(_root_requests(config,prefix,self.declarations))
                queue.extend((request,local)for request,local in own)
            else:
                ordinary=build_basic_brain_plan(config)
                for request in ordinary.requests:own.append((original_request(request,prefix),request))
                buffers.extend(BasicBrainBufferSpec(prefix+item.qualified_name,item.dtype,item.shape,item.persistent)
                    for item in ordinary.nonweight_buffers)
                count=metadata.get("expert_count",0)if layout is None else layout["experts"]
                if type(count)is not int or not 0<=count<=len(parent.owners)//4:
                    raise ValueError("Basic retained expert loop exceeds its actual current owner frontier")
            # NativeRegion's recall projection is actual constructor order;
            # it is preserved for nested regions and new only at top level.
            recall=recall_owner(0,config.d_model,config.vsa_dim)._replace(name=prefix+"recall_projection")
            direct(recall)
            if not children:
                # Same ordinary TernaryExpert plus route constructor, without
                # grow_expert's .to(), process-RNG prototype or legacy setter.
                for index in range(count):
                    entry=BasicBrainGrowthEntry("expert",index,1,config.max_seq_len)
                    requests,_recipes,_specs=basic_growth_entry_recipe(ordinary,entry)
                    for request in requests:extras.append(original_request(request,prefix))
            nap_layout=source.nap_receiving_layout(prefix+"decoder")if not children else ()
            if nap_layout:
                for ffn,levels in nap_layout:
                    if ffn>=config.n_layers:raise ValueError("Basic retained Nap references an absent original FFN")
                    for level,(interval,rank,experts)in enumerate(levels):
                        if experts>len(parent.owners)//3:raise ValueError("Basic retained Nap exceeds its actual owner closure")
                        for expert in range(experts):
                            entry=BasicBrainGrowthEntry("nap-expert",expert,1,config.max_seq_len,(ffn,level,interval,rank))
                            requests,_recipes,_specs=basic_growth_entry_recipe(ordinary,entry)
                            for request in requests:extras.append(original_request(request,prefix))
            growth_plan=None;born_experts=0
            if not children:
                baseline=born.get(prefix,{});layers=baseline.get("blocks",set());experts=baseline.get("experts",set())
                if(not layers or layers!=set(range(len(layers)))or experts!=set(range(len(experts)))
                        or baseline.get("prototypes",set())!=experts or len(layers)>config.n_layers or len(experts)>count):
                    raise ValueError("Basic retained growth lost its immutable descriptor7 initial leaf frontier")
                growth_plan=build_basic_brain_plan(replace(config,n_layers=len(layers)))
                born_experts=len(experts)
            return _Node(parent,ancestry,prefix,identity,config,tuple(children),tuple(own),tuple(extras),count,growth_plan,born_experts,nap_layout)
        self.nodes=tuple(node(parent,ancestry,"decoder.regions."+str(index)+".",
            RegionIdentity(region["regionId"],region["sourceId"],source.connected_regions["regions"][index]["generationSha256"]),layout)
            for index,((parent,ancestry,layout),region)in enumerate(zip(source.constructor_inputs(),self.descriptor["regions"])))
        for item in exchange_owners(tuple(value.config.d_model for value in self.nodes)):direct(item)
        queue.extend(_root_requests(self.config,"",self.declarations))
        direct(modality_selector_owner(self.descriptor["shape"]))
        self.queue=tuple(queue);self.requests=tuple(request for request,_local in queue)
        self.owner_declarations=tuple(self.declarations[item.name]for item in parsed)
        self.owner_recipes=tuple(BasicBrainOwnerRecipe(self.declarations[item.name],item.initial_level,0 if item.layout.bias else None)for item in parsed)
        self.nonweight_buffers=tuple(buffers)
        self.shape=tuple(self.descriptor["shape"].items())
        self.record_sha256=self.descriptor["sha256"]
        request_names=[]
        from .basic_table_layout import validate_table_declaration
        from .basic_gain_layout import gain_leaf
        from .basic_convolution_layout import convolution_bias_declaration
        from .basic_liquid_layout import cfc_owner_declarations
        from .basic_ltc_layout import ltc_owner_recipes
        from .basic_router_layout import router_projection_recipes
        for request in self.requests:
            d=request.declaration
            if request.kind=="linear":names=(d.qualified_name,)
            elif request.kind in("embedding","column-codebook","rms","scalar"):
                names=(validate_table_declaration(gain_leaf(d)if request.kind in("rms","scalar")else d)[0],)
            elif request.kind=="convolution":
                bias=convolution_bias_declaration(d);names=(d.owner_name,)+(()if bias is None else(validate_table_declaration(bias)[0],))
            elif request.kind=="cfc":names=tuple(item[0]for item in cfc_owner_declarations(d))
            elif request.kind=="ltc":names=tuple(item.qualified_name for item in ltc_owner_recipes(d))
            else:names=tuple(item.qualified_name for item in router_projection_recipes(d))
            request_names.extend(names)
        if len(set(request_names))!=len(request_names)or any(name not in self.declarations for name in request_names):
            raise ValueError("Basic actual connected constructor queue omitted/aliased its immutable learned recipe")
        self.initial_owner_names=tuple(request_names)
        self.declarations=dict(self.declarations)
        nodes=[];pending=list(self.nodes)
        while pending:
            item=pending.pop();nodes.append((item,_config_stamp(item.config),item.config.native_architecture));pending.extend(item.children)
        _PLANS.add(self)
        _ORIGINS[self]=(source,self.config,_config_stamp(self.config),self.descriptor,self.record_sha256,self.nodes,self.queue,self.requests,
            self.owner_declarations,self.owner_recipes,self.nonweight_buffers,self.shape,self.initial_owner_names,self.thread,_methods(),tuple(self.declarations.items()),tuple(nodes))

    def build_roots(self,domain):return _build_roots(self,domain)
    @property
    def seed(self):return self.descriptor["shape"]["seed"]
    @property
    def auxiliary_reservation_bytes(self):
        # Current/expected/before/constructor bank windows share the ONE
        # domain control custody; no unpriced per-parent domain is created.
        actual=self.source.nonweight_bytes
        bank=self.source.rng_bytes
        return 65536+2*actual+4096*len(self.requests)+4*bank


def _root_requests(config,prefix,declarations):
    from .basic_liquid_layout import BasicCfCDeclaration
    from .basic_ltc_layout import BasicLtcDeclaration
    from .basic_router_layout import BasicRouterDeclaration
    result=[]
    for name in("memory_bridge","idea_adapter.0","idea_adapter.2"):
        actual=declarations[prefix+name]
        local=BasicMatrixDeclaration(name,actual.layout,actual.shared_scale)
        result.append((BasicBrainRequest(prefix+name,"linear",actual),BasicBrainRequest(name,"linear",local)))
    router=BasicRouterDeclaration("router",config.idea_dim,config.router_neurons,config.membrane_leak,config.firing_threshold,
        config.stdp_learning_rate,config.stdp_tau_pre,config.stdp_tau_post,config.stdp_a_plus,config.stdp_a_minus)
    result.append((BasicBrainRequest(prefix+"router","router",router._replace(module_name=prefix+"router")),BasicBrainRequest("router","router",router)))
    cell=(BasicCfCDeclaration("liquid.cell",config.idea_dim,config.idea_dim)if config.liquid_mode=="cfc"else
        BasicLtcDeclaration("liquid.cell",config.idea_dim,config.idea_dim,max(1,int(config.liquid_steps))))
    result.append((BasicBrainRequest(prefix+"liquid.cell",config.liquid_mode,cell._replace(module_name=prefix+"liquid.cell")),
        BasicBrainRequest("liquid.cell",config.liquid_mode,cell)))
    actual=declarations[prefix+"liquid.controls"];local=BasicMatrixDeclaration("liquid.controls",actual.layout,actual.shared_scale)
    result.append((BasicBrainRequest(prefix+"liquid.controls","linear",actual),BasicBrainRequest("liquid.controls","linear",local)))
    return tuple(result)


def issue_basic_connected_plan(source):return BasicConnectedPlan(_KEY,_source(source))


def require_basic_connected_plan(plan):
    original=_ORIGINS.get(plan)
    if(type(plan)is not BasicConnectedPlan or plan not in _PLANS or original is None
            or(plan.source,plan.config)!=original[:2]or plan not in _SEALED_PLANS and _config_stamp(plan.config)!=original[2]
            or plan.descriptor is not original[3]or plan.record_sha256!=original[4]
            or any(actual is not expected for actual,expected in zip((plan.nodes,plan.queue,plan.requests,plan.owner_declarations,
                plan.owner_recipes,plan.nonweight_buffers,plan.shape,plan.initial_owner_names),original[5:13]))
            or plan.thread!=original[13]or plan.thread!=threading.get_ident()or _methods()!=original[14]
            or tuple(plan.declarations.items())!=original[15]
            or any(plan not in _SEALED_PLANS and _config_stamp(node.config)!=stamp or node.config.native_architecture is not descriptor for node,stamp,descriptor in original[16])):
        raise TypeError("Basic connected private constructor plan changed its actual original recipe")
    from .basic_connected_factory import _CLOSED,_RETIRING,require_basic_connected_memory_host
    retirement=_RETIRING.get(plan.source)
    if plan.source in _CLOSED or retirement is not None and retirement[9]is not None:
        require_basic_connected_memory_host(plan.source,plan.source.domain)
    else:_source(plan.source)
    return plan


class _ConnectedConstructor:
    # Argument parsing is the SAME reviewed ordinary class math, not another
    # native operator implementation. _next returns its exact local role;
    # _consume alone maps that role to the privately pre-issued final request.
    construct=_BasicBrainConstructor.construct
    _table_request=_BasicBrainConstructor._table_request
    construct_column_table=_BasicBrainConstructor.construct_column_table
    construct_temporal=_BasicBrainConstructor.construct_temporal
    construct_router=_BasicBrainConstructor.construct_router
    def __init__(self,key,domain,plan):
        if key is not _KEY:raise TypeError("Basic connected backend has no caller-issued constructor")
        self.domain,self.plan,self.cursor,self.busy,self.closed=domain,plan,0,False,False
        self.returned=weakref.WeakKeyDictionary();self.thread=threading.get_ident()
        names=("require","_next","_consume","construct","_table_request","construct_column_table","construct_temporal","construct_router","initialize_fresh_projection")
        _BACKENDS.add(self);_CURSORS[self]=0
        _BACKEND_ORIGINS[self]=(domain,plan,self.thread,tuple((name,getattr(type(self),name))for name in names))
    def require(self):
        from .basic_native_factory import _BIRTH,basic_brain_binding
        from .native_projection_construction import _FACTORY
        from .native_core_paging import current_native_core_pager
        original=_BACKEND_ORIGINS.get(self)
        if(self not in _BACKENDS or original is None or(self.domain,self.plan,self.thread)!=original[:3]or self.closed
                or self.thread!=threading.get_ident()or _BUILD.get()is not self or _FACTORY.get()is not self
                or _BIRTH.get()is not self.domain or not self.domain._busy or self.domain._phase!="deferred"
                or current_native_core_pager()is not self.domain.pager or _CURSORS.get(self)!=self.cursor
                or basic_brain_binding(self.domain)[1]is not self.plan):
            raise RuntimeError("Basic connected constructor lost its actual lexical same-domain queue")
        for name,function in original[3]:
            method=getattr(self,name)
            if type(method)is not MethodType or method.__self__ is not self or method.__func__ is not function:
                raise RuntimeError("Basic original connected constructor was rebound during an admission")
        require_basic_connected_plan(self.plan)
        type(self.plan.source).require_target_controls(self.plan.source)
        return self
    def _next(self,kind):
        self.require()
        if self.busy or self.cursor>=len(self.plan.queue):raise RuntimeError("Basic connected constructor cannot append/reenter an unplanned leaf")
        actual,local=self.plan.queue[self.cursor]
        if actual.kind!=kind or local.kind!=kind:raise TypeError("Basic connected constructor changed original operator order")
        return local
    def _consume(self,local):
        self.require();actual,expected=self.plan.queue[self.cursor]
        if local is not expected:raise TypeError("Basic connected native return has another original local request")
        self.busy=True
        try:
            # NativeRegion's new recall helper opens an ordinary fresh pager
            # scope. The authentic connected backend owns a stricter inner
            # DEFERRED scope for EVERY final destination, including genesis
            # links. No random/fill/setter can reach a parent destination.
            with self.domain.pager.construction(from_checkpoint=True):
                result=type(self.domain).construct_planned_view(self.domain,actual)
            self.require();_source(self.plan.source,self.domain)
            self.returned[result]=actual;self.cursor+=1;_CURSORS[self]=self.cursor
            return result
        finally:self.busy=False
    def initialize_fresh_projection(self,view,*,level):
        self.require();request=self.returned.get(view)
        if(request is None or request.initial_level is None or type(level)is not int or request.initial_level!=level
                or not view._native_loading_checkpoint):
            raise TypeError("Basic connected source initializer cannot write a retained/fresh unpublished destination")


def _build_region(node,backend,retained):
    from .connected_regions import NativeRegion,ConnectedOmniDecoder,ConnectedModalityHub
    from .model import TernaryExpert,PackedAdaptiveBitLinear
    nested=None
    if node.children:
        children=tuple(_build_region(child,backend,retained)for child in node.children)
        decoder=ConnectedOmniDecoder.__new__(ConnectedOmniDecoder);retained.append(decoder)
        ConnectedOmniDecoder.__init__(decoder,node.config,children)
        modalities=ConnectedModalityHub.__new__(ConnectedModalityHub);retained.append(modalities)
        ConnectedModalityHub.__init__(modalities,decoder)
        # Actual source data/containers, not a replacement neural model. The
        # original single graph class owns every child in the final tree.
        nested=_RegionalRoots(decoder,modalities)
    region=NativeRegion.__new__(NativeRegion);retained.append(region)
    backend.plan.source.bind_region_constructor(node,region,backend.domain)
    NativeRegion.__init__(region,node.identity,node.config,connected=nested,core_pager=backend.domain.pager,resource_policy=backend.domain.policy)
    type(backend.plan.source).initialize_region_controls(backend.plan.source,node,region)
    if not node.children:
        for _index in range(node.experts):
            expert=TernaryExpert(node.config.d_model,max(16,node.config.d_ff//2));retained.append(expert)
            route=PackedAdaptiveBitLinear(node.config.d_model,1,scale=math.sqrt(3./(2.*node.config.d_model)))
            retained.append(route);region.decoder.experts.append(expert);region.decoder.expert_prototypes.append(route)
        if node.nap_layout:
            import torch
            from .nap_memory import NapLowRankExpert,NapMemoryLevel
            for ffn_index,levels in node.nap_layout:
                ffn=region.decoder.blocks[ffn_index].feed_forward
                if "nap_levels"in ffn._modules:raise RuntimeError("Basic retained Nap cannot replace original receiving contacts")
                ffn.nap_levels=torch.nn.ModuleList();retained.append(ffn.nap_levels)
                for interval,rank,count in levels:
                    receiving=NapMemoryLevel(node.config.d_model,rank,interval)
                    ffn.nap_levels.append(receiving)
                    for _index in range(count):
                        receiving.experts.append(NapLowRankExpert(node.config.d_model,rank))
                        receiving.routes.append(PackedAdaptiveBitLinear(node.config.d_model,1,bias=False))
        type(backend.plan.source).enroll_growth_leaf(backend.plan.source,node,region)
    backend.require();return region


def _build_roots(plan,domain):
    import torch
    from .connected_regions import ConnectedOmniDecoder,ConnectedModalityHub
    from .native_projection_construction import native_projection_construction
    from .model import PackedAdaptiveBitLinear
    from .spiking import AssociativeSpikingRouter
    from .liquid import LiquidController
    require_basic_connected_plan(plan);_source(plan.source,domain)
    if domain in _PENDING or domain in _FORESTS or _BUILD.get()is not None:
        raise RuntimeError("Basic connected graph cannot replace/reenter an existing actual forest")
    roots={};retained=[];_PENDING[domain]=(plan,roots,retained)
    backend=_ConnectedConstructor(_KEY,domain,plan);token=_BUILD.set(backend)
    try:
        with native_projection_construction(backend):
            backend.require();regions=tuple(_build_region(node,backend,retained)for node in plan.nodes)
            roots["decoder"]=ConnectedOmniDecoder(plan.config,regions)
            roots["memory_bridge"]=PackedAdaptiveBitLinear(plan.config.vsa_dim,plan.config.idea_dim,bias=True)
            roots["idea_adapter"]=torch.nn.Sequential(PackedAdaptiveBitLinear(plan.config.idea_dim,2*plan.config.idea_dim,bias=True),
                torch.nn.SiLU(),PackedAdaptiveBitLinear(2*plan.config.idea_dim,plan.config.idea_dim,bias=True))
            c=plan.config
            roots["router"]=AssociativeSpikingRouter(c.idea_dim,c.router_neurons,leak=c.membrane_leak,threshold=c.firing_threshold,
                learning_rate=c.stdp_learning_rate,tau_pre=c.stdp_tau_pre,tau_post=c.stdp_tau_post,a_plus=c.stdp_a_plus,a_minus=c.stdp_a_minus,metaplasticity_rate=0.)
            roots["liquid"]=LiquidController(c.idea_dim,mode=c.liquid_mode,solver_steps=c.liquid_steps)
            roots["modalities"]=ConnectedModalityHub(roots["decoder"])
            backend.require()
            if backend.cursor!=len(plan.queue):raise TypeError("Basic actual connected forest omitted an original constructor request")
            for module in roots.values():module.eval()
            type(plan.source).initialize_root_controls(plan.source,roots)
            from .basic_brain_controls import register_basic_brain_control_roots
            register_basic_brain_control_roots(domain,roots)
            from .basic_connected_growth import seal_basic_connected_growth_views
            seal_basic_connected_growth_views(domain,roots)
            _FORESTS[domain]=(plan,tuple((name,weakref.ref(value))for name,value in roots.items()),_connected_tree(roots,domain))
            return roots
    finally:
        backend.closed=True;_BUILD.reset(token);_BACKEND_ORIGINS.pop(backend,None);_CURSORS.pop(backend,None)


def connected_constructor_for(domain):
    value=_BUILD.get()
    if type(value)is not _ConnectedConstructor or value not in _BACKENDS or value.domain is not domain:
        raise TypeError("Basic connected metadata enrollment needs its actual original native constructor")
    return value.require()


def _connected_tree(roots,domain):
    """Original graph identities; only actual typed control/memory actors vary."""
    from .basic_packed_owner import BasicPackedOwner
    from .basic_connected_activity import basic_connected_activity_field
    from .basic_router import require_basic_router_view,BasicAssociativeSpikingRouter
    from .basic_brain_controls import _MODULES
    from . import connected_regions as C
    def borrowed(module):
        names=[]
        if isinstance(module,C._BorrowedRegionalModule):names.extend(("regions","widths"))
        if type(module)is C._BorrowedSequence:names.append("values")
        if type(module)is C._JoinedWorkspace:names.extend(("exchange","slots","query_chunk_slots"))
        if type(module)in(C._JoinedHead,C._BorrowedGains):names.append("field")
        if isinstance(module,C._BorrowedLearningHead):names.append("_borrowed_learning_heads")
        if type(module)is C.ConnectedToolRouteHead:names.extend(("regions","widths"))
        if type(module)is C.ConnectedArgumentHead:names.append("dimensions")
        if type(module)is C.ConnectedModalityHub:names.extend(("connected_decoder","config","widths"))
        if type(module)is C._ConnectedMediaModule:names.extend(("hub","modality","image_size","samples","frames"))
        if type(module)is C.NativeRegion:names.extend(("identity","config"))
        if type(module)is C.ConnectedOmniDecoder:names.extend(("config","widths","blocks","experts","expert_prototypes"))
        def identity(value):
            if type(value)is C._BorrowedSequence:
                from .basic_connected_growth import basic_connected_growth_view_field
                if basic_connected_growth_view_field(domain,value,"values"):
                    return "typed-connected-growth-view",type(value),id(value)
                return type(value),id(value)
            if type(value)in(str,int,float,bool,type(None)):return type(value),value
            if type(value)is tuple:return tuple(identity(item)for item in value)
            return type(value),id(value)
        from .basic_connected_growth import basic_connected_growth_view_field
        return tuple((name,("typed-connected-growth-values",)if basic_connected_growth_view_field(domain,module,name)
            else identity(getattr(module,name)))for name in dict.fromkeys(names))
    dynamic_blocks={}
    pending=list(roots.items())
    while pending:
        path,module=pending.pop()
        if type(module)is BasicAssociativeSpikingRouter:
            origin=require_basic_router_view(module)
            dynamic_blocks[origin.topology.registry]=path+".synapses.blocks"
        pending.extend((path+"."+key,child)for key,child in module._modules.items()if child is not None)
    from .basic_connected_memory import basic_connected_memory_tree_roots
    memories={root:path for path,root in basic_connected_memory_tree_roots(domain)}
    records=[];seen=set();pending=list(reversed(tuple(roots.items())))
    while pending:
        path,module=pending.pop()
        if id(module)in seen:raise TypeError("Basic connected graph contains a module alias/cycle")
        seen.add(id(module))
        if any(name.startswith("_ultra_")or name=="ultra_regional"for name in(*module.__dict__,*module._modules)):
            raise TypeError("Plain Basic connected graph cannot acquire fake Ultra owners/backend flags")
        if module in memories:
            if memories[module]!=path:raise TypeError("Basic actual memory container was aliased outside its private namespace")
            continue
        children=tuple((key,child)for key,child in module._modules.items()if child is not None and child not in memories)
        if module in dynamic_blocks:
            if dynamic_blocks[module]!=path:raise TypeError("Basic actual sparse topology was aliased")
            children=()
        control=_MODULES.get(module)
        controls=()if control is None else control[1]
        buffers=()if type(module)is BasicPackedOwner else tuple((name,
            ("typed-control",control[2])if name in controls else
            ("typed-regional-activity",)if basic_connected_activity_field(domain,module,name)else
            ("typed-router",)if path.endswith((".population",".synapses"))or type(module)is BasicAssociativeSpikingRouter else
            None if value is None else weakref.ref(value))for name,value in module._buffers.items())
        if any(value is not None for value in module._parameters.values()):raise TypeError("Basic actual connected graph acquired a floating learned Parameter")
        records.append((path,weakref.ref(module),type(module),id(module._modules),id(module._buffers),id(module._parameters),
            tuple((key,weakref.ref(child))for key,child in children),tuple(module._parameters),
            frozenset(module._non_persistent_buffers_set),buffers,module.training,borrowed(module)))
        pending.extend((path+"."+key,child)for key,child in reversed(children))
    return tuple(records)


def require_basic_connected_forest(domain):
    from .basic_native_factory import basic_brain_binding
    brain,plan=basic_brain_binding(domain);require_basic_connected_plan(plan)
    original=_FORESTS.get(domain)
    if original is None or original[0]is not plan:
        raise TypeError("Basic connected domain lacks its actual completed constructor RETURN")
    roots={name:reference()for name,reference in original[1]}
    if(tuple(roots)!=("decoder","memory_bridge","idea_adapter","router","liquid","modalities")
            or any(root is None or brain.__dict__.get(name)is not root or domain._root._modules.get(name)is not root for name,root in roots.items())):
        raise BasicSourceIntegrityError("Basic connected host/root fields replaced original final modules")
    from .basic_brain_controls import require_basic_brain_control_fields
    require_basic_brain_control_fields(domain)
    from .basic_connected_memory import require_basic_connected_memory_callbacks
    require_basic_connected_memory_callbacks(domain)
    from .basic_connected_activity import require_basic_connected_activity_fields
    require_basic_connected_activity_fields(domain)
    from .basic_connected_memory import basic_connected_memory_roots
    from .basic_substrate import basic_substrate_module_root
    memories=dict(basic_connected_memory_roots(domain))
    expected=tuple(roots)+(("memory",)if "memory"in memories else())
    if tuple(domain._root._modules)!=expected or "memory"in memories and domain._root._modules["memory"]is not basic_substrate_module_root(memories["memory"]):
        raise BasicSourceIntegrityError("Basic connected Root acquired an unissued external namespace")
    from .basic_connected_growth import basic_connected_growth_born_tree
    if basic_connected_growth_born_tree(domain,_connected_tree(roots,domain))!=original[2]:
        raise BasicSourceIntegrityError("Basic original connected module/control geometry changed outside its actual typed actors")
    return roots


def seal_basic_connected_plan(plan,source):
    from .basic_connected_factory import _RUNTIME_RETURNS
    require_basic_connected_plan(plan)
    receipt=_RUNTIME_RETURNS.get(source.domain)
    if plan.source is not source or receipt is None or receipt[1]is not plan or receipt[2]is not source:
        raise TypeError("Basic connected born recipe seals only after the actual whole-source constructor RETURN")
    _SEALED_PLANS.add(plan)


def bind_private_basic_connected_forest(namespace,private):
    from .basic_training_namespace import require_basic_namespace_preparation,require_basic_namespace_tree
    from .basic_native_factory import _BRAIN_PLANS
    require_basic_namespace_preparation(namespace);require_basic_namespace_tree(namespace,private)
    info=_BRAIN_PLANS[private];plan=info[0];require_basic_connected_plan(plan)
    original=_FORESTS.get(namespace.original)
    if(original is None or original[0]is not plan or namespace.private_domain is not private
            or private in _FORESTS or _BRAIN_PLANS[namespace.original][0]is not plan):
        raise TypeError("Basic private connected forest lacks its actual original issued namespace")
    roots={name:reference()for name,reference in original[1]}
    if any(value is None or private._root._modules.get(name)is not value for name,value in roots.items()):
        raise TypeError("Basic private connected forest may borrow only the actual original six roots")
    from .basic_brain_growth import prepare_basic_brain_growth_namespace
    prepare_basic_brain_growth_namespace(namespace,private)
    from .basic_connected_growth import basic_connected_growth_born_tree
    _FORESTS[private]=(plan,original[1],basic_connected_growth_born_tree(private,_connected_tree(roots,private)))
    _PRIVATE_FORESTS[namespace]=(namespace.original,private,plan,_FORESTS[private])


def retire_private_basic_connected_forest(namespace):
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace,restored=True)
    original=_PRIVATE_FORESTS.get(namespace)
    if original is None:return
    if(namespace.original is not original[0]or namespace.private_domain is not original[1]
            or _FORESTS.get(original[1])is not original[3]):
        raise BasicSourceIntegrityError("Basic private forest retirement refuses another actual namespace receipt")
    _FORESTS.pop(original[1],None);_PRIVATE_FORESTS.pop(namespace,None)


def retire_basic_connected_forest(domain):
    from .basic_native_factory import basic_brain_binding
    brain,plan=basic_brain_binding(domain)
    if(type(plan)is not BasicConnectedPlan or plan not in _PLANS or domain._phase!="closing"or not domain._busy
            or any(not owner._closed for owner in domain._children)or plan.source.domain is not domain):
        raise RuntimeError("Basic connected forest cleanup needs the actual original Root canonical close ACKs")
    original=_FORESTS.get(domain);pending=_PENDING.get(domain)
    roots={}if pending is None else pending[1]
    if original is not None:roots={name:reference()for name,reference in original[1]}
    for name,root in roots.items():
        actual=brain.__dict__.get(name)
        if actual is root:brain.__dict__.pop(name,None)
        elif actual is not None:raise RuntimeError("Basic connected cleanup refuses a foreign host root")
    from .basic_connected_factory import retire_basic_connected_host
    retire_basic_connected_host(plan.source,domain)
    _FORESTS.pop(domain,None);_PENDING.pop(domain,None)
    _ORIGINS.pop(plan,None);_PLANS.discard(plan)
