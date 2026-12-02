"""Actual plain-router birth participants; not a second store/backend.

The complete native factory/route/micro-step joins are deliberately pending.
Existing component domains cannot mint this source: only a real source-fixed
router declaration in the actual native factory's current birth may do so.
No DATA coverage flag, callback-shaped token or old Ultra attributes qualify.
"""
from __future__ import annotations

import threading
import weakref
from typing import NamedTuple

import torch

from .basic_router_layout import validate_router_declaration,router_projection_recipes
from .basic_packed_owner import BasicPackedOwner,BasicSourceIntegrityError


_KEY=object()
_BIRTHS=weakref.WeakSet()
_ORIGINALS=weakref.WeakKeyDictionary()
_VIEWS=weakref.WeakKeyDictionary()
_TOPOLOGIES=weakref.WeakKeyDictionary()
_SYNAPSES=weakref.WeakKeyDictionary()
_RESTORED_BLOCKS=weakref.WeakKeyDictionary()
_NAMESPACES=weakref.WeakKeyDictionary()
_PRIVATE_TOPOLOGIES=weakref.WeakKeyDictionary()


def router_declarations_for_domain(domain):
    from .basic_native_factory import _COMPONENT_ORIGINS,_BRAIN_PLANS
    origin=_COMPONENT_ORIGINS.get(domain)
    if origin is None:return ()
    if origin[0]=="router-v1":return origin[3]
    if origin[0]=="brain-v1":
        info=_BRAIN_PLANS.get(domain)
        if info is None or info[0]is not origin[3]:raise TypeError("router brain plan lost its private original binding")
        return tuple(request.declaration for request in info[0].requests if request.kind=="router")
    return ()


def prepare_basic_router_birth(domain,declaration,sources):
    """A genuine factory arm must pass BOTH actual initializer-return sources."""
    from .basic_native_factory import(require_basic_domain,_BIRTH,_COMPONENT_ORIGINS,
        BasicBirthSource,_DeferredOwnerCustody,_SOURCES,_DEFERRED,_CONV_RETURNS)
    from .native_core_paging import current_native_core_pager
    require_basic_domain(domain)._require_origin();validate_router_declaration(declaration)
    component=_COMPONENT_ORIGINS.get(domain)
    if(component is None or not any(declaration is d for d in router_declarations_for_domain(domain))
            or _BIRTH.get()is not domain or not domain._busy or domain._phase not in("birthing","deferred")
            or domain._thread!=threading.get_ident()or current_native_core_pager()is not domain.pager
            or type(sources)is not tuple or len(sources)!=2):
        raise TypeError("plain router birth needs its actual original native-factory scope")
    owners=[]
    for source,recipe in zip(sources,router_projection_recipes(declaration)):
        if not((type(source)is BasicBirthSource and source in _SOURCES)or
                (type(source)is _DeferredOwnerCustody and source in _DEFERRED)):
            raise TypeError("plain router birth refuses caller-created source capabilities")
        owner=_CONV_RETURNS.get(source)
        if(type(owner)is not BasicPackedOwner or source.domain is not domain or source.owner is not owner
                or owner not in domain._children or owner._phase!="idle"
                or owner.owner_id!=recipe.qualified_name or owner.layout!=recipe.layout
                or source.declaration.shared_scale!=recipe.shared_scale
                or not domain._restoring and not source.complete):
            raise TypeError("plain router needs both actual complete projection initializer returns")
        owners.append(owner)
    return BasicRouterBirthSource(_KEY,domain,declaration,sources,tuple(owners))


def require_basic_router_birth(value):
    from .basic_native_factory import require_basic_domain,_BIRTH,_COMPONENT_ORIGINS
    original=_ORIGINALS.get(value)if type(value)is BasicRouterBirthSource else None
    if type(value)is not BasicRouterBirthSource or value not in _BIRTHS or original is None:
        raise TypeError("plain router source has no actual private birth issuer")
    domain,declaration,sources,owners,thread,activity,projections=original
    require_basic_domain(domain)._require_origin();component=_COMPONENT_ORIGINS.get(domain)
    if(value.domain is not domain or value.declaration is not declaration or value.sources is not sources
            or value.owners is not owners or threading.get_ident()!=thread or _BIRTH.get()is not domain
            or value._projections is not projections
            or not domain._busy or domain._phase not in("birthing","deferred")
            or component is None or not any(declaration is d for d in router_declarations_for_domain(domain))):
        raise RuntimeError("plain router lost its original actual birth context")
    for owner,state,metadata,digests in projections:
        if(owner._canonical_state is not state or owner._metadata()!=metadata
                or not domain._restoring and owner._digests()!=digests):
            raise BasicSourceIntegrityError("plain router projection changed during activity birth")
    if domain._restoring:
        from .basic_native_state import require_basic_restore_guard
        require_basic_restore_guard(domain._restore_guard,domain)
    return value


class BasicRouterBirthSource:
    """Strong before-quota custody, not an executable imported descriptor."""
    def __init__(self,key,domain,declaration,sources,owners):
        if key is not _KEY:raise TypeError("plain router birth source is factory-private")
        self.domain,self.declaration,self.sources,self.owners=domain,declaration,sources,owners
        self._projections=tuple((owner,owner._canonical_state,owner._metadata(),owner._canonical_digest)for owner in owners)
        _BIRTHS.add(self)
        _ORIGINALS[self]=domain,declaration,sources,owners,threading.get_ident(),None,self._projections
        require_basic_router_birth(self)
    @property
    def activity(self):return _ORIGINALS[self][5]
    def bind_activity(self,value):
        require_basic_router_birth(self)
        from .basic_router_activity import BasicRouterActivity,_ACTIVITIES
        if type(value)is not BasicRouterActivity or value not in _ACTIVITIES:
            raise TypeError("router activity is not its actual privately issued allocation owner")
        before=_ORIGINALS[self]
        if before[5]not in(None,value):raise RuntimeError("router source already retains another actual activity participant")
        _ORIGINALS[self]=before[:5]+(value,before[6])
        from .basic_native_factory import _ROUTER_ACTIVITIES
        values=_ROUTER_ACTIVITIES[self.domain]
        if value not in values:values.append(value)
    def require(self):return require_basic_router_birth(self)
    def retry_cleanup(self):
        # Read authority has ended; settle only the original allocation actor.
        actual=_ORIGINALS.get(self)
        if actual is not None and actual[5]is not None:actual[5].close()


def retire_router_activity_binding(birth,activity):
    """Cleanup ACK only; actual actor issued its private retired receipt."""
    from .basic_router_activity import require_retired_router_activity
    require_retired_router_activity(activity,birth)
    original=_ORIGINALS.get(birth)
    if original is None or original[5]not in(None,activity):raise RuntimeError("router activity has another original birth owner")
    _ORIGINALS[birth]=original[:5]+(None,original[6])


class BasicRouterOrigin(NamedTuple):
    declaration:object
    input_owner:BasicPackedOwner
    output_owner:BasicPackedOwner
    activity:object
    synapses:object
    topology:object
    modules:dict
    buffers:dict
    parameters:dict
    domain:object


def require_basic_router_view(view):
    original=_VIEWS.get(view)if type(view)is BasicAssociativeSpikingRouter else None
    if type(view)is not BasicAssociativeSpikingRouter or original is None:
        raise TypeError("plain router view needs its actual private native constructor")
    if(view._modules is not original.modules or view._buffers is not original.buffers
            or view._parameters is not original.parameters or original.parameters or view.training
            or tuple(view._modules)!=("input_projection","output_projection","population","synapses")
            or tuple(view._modules.values())!=(original.input_owner,original.output_owner,original.activity.population,original.synapses)
            or tuple(view._buffers)!=("active_prefix_neurons","region_ends")
            or any(name.startswith("_ultra_")for name in view.__dict__)
            or any(getattr(view,name,{})for name in("_forward_hooks","_forward_pre_hooks","_backward_hooks","_backward_pre_hooks"))):
        raise BasicSourceIntegrityError("plain router changed its original actual module/role closure")
    original.activity.require();original.topology.require()
    synapse=_SYNAPSES.get(original.synapses)
    if(synapse is None or original.synapses._modules is not synapse[0]or original.synapses._buffers is not synapse[1]
            or original.synapses._parameters is not synapse[2]or synapse[2]
            or tuple(synapse[0])!=("blocks",)or synapse[0]["blocks"]is not original.topology.registry
            or tuple(synapse[1])!=("pre_trace","post_trace","plasticity_events","decay_cycles")
            or any(synapse[1][name]is not original.activity.values["synapses."+name]for name in synapse[1])):
        raise BasicSourceIntegrityError("plain recurrence changed its actual trace/control closure")
    if any(original.buffers[name]is not original.activity.values[name]for name in original.buffers):
        raise BasicSourceIntegrityError("plain router replaced an original structural activity field")
    for owner,recipe in zip((original.input_owner,original.output_owner),router_projection_recipes(original.declaration)):
        if owner.owner_id!=recipe.qualified_name or owner.layout!=recipe.layout:
            raise BasicSourceIntegrityError("plain router projection replaced its original shape/name")
    return original


def router_views(domain):
    from .basic_native_factory import _COMPONENT_ORIGINS,require_basic_domain
    require_basic_domain(domain)._require_origin()
    original=_COMPONENT_ORIGINS.get(domain)
    declarations=router_declarations_for_domain(domain)
    if not declarations:raise TypeError("domain has no actual plain router factory inventory")
    views=tuple(domain._nodes.get(d.module_name)for d in declarations)
    for declaration,view in zip(declarations,views):
        if require_basic_router_view(view).declaration is not declaration:
            raise BasicSourceIntegrityError("plain router has another exact source-fixed factory declaration")
    return views


def router_state_tensors(domain):
    result={}
    for view in router_views(domain):
        origin=require_basic_router_view(view)
        for name,value in origin.activity.values.items():
            result["state.basic_router_activity."+origin.declaration.module_name+"."+name]=value
    return result


def router_owner_declarations(domain):
    from .basic_native_factory import BasicMatrixDeclaration
    fixed={declaration.qualified_name:declaration for declaration,_scale in domain._declarations}
    result=[]
    for name,owner in domain._owners.items():
        if name in fixed:result.append(fixed[name])
        else:result.append(BasicMatrixDeclaration(name,owner.layout,1.))
    return tuple(result)


class BasicRestoredRouterBlock:
    def __init__(self,key,domain,topology,name,owner,source):
        if key is not _KEY:raise TypeError("restored plain block origin is private")
        self.topology,self.key,self.owner,self.source=topology,name,owner,source
        self.recipe=router_block_recipe(topology.declaration,name)
        _RESTORED_BLOCKS[self]=weakref.ref(domain),topology,name,weakref.ref(owner),weakref.ref(source),self.recipe


def require_restored_router_block(value,topology):
    original=_RESTORED_BLOCKS.get(value)if type(value)is BasicRestoredRouterBlock else None
    if(original is None or original[1]is not topology or value.topology is not topology or value.key!=original[2]
            or value.owner is not original[3]()or value.source is not original[4]()or value.recipe is not original[5]):
        raise TypeError("plain restored block has another original actual loader receipt")
    return value


def attach_restored_router_block(domain,topology,name,owner,source):
    from .basic_native_state import require_basic_restore_guard
    from .basic_native_factory import _BIRTH,_DEFERRED,_DeferredOwnerCustody,_CONV_RETURNS
    require_basic_restore_guard(domain._restore_guard,domain)
    if(_BIRTH.get()is not domain or not domain._busy or domain._phase!="deferred"
            or type(source)is not _DeferredOwnerCustody or source not in _DEFERRED or source.domain is not domain
            or _CONV_RETURNS.get(source)is not owner or source.owner is not owner or not owner._native_loading_checkpoint):
        raise TypeError("restored sparse topology needs actual deferred initializer RETURN")
    receipt=BasicRestoredRouterBlock(_KEY,domain,topology,name,owner,source)
    topology.append(receipt)
    return receipt


class BasicSparseTopology:
    def __init__(self,key,view,declaration,registry):
        if key is not _KEY:raise TypeError("plain sparse topology is actual-view private")
        self.view_ref,self.declaration,self.registry=weakref.ref(view),declaration,registry
        self._modules,self._owners,self._receipts=registry._modules,{},{}
        _TOPOLOGIES[view]=self
    def require(self):
        view=self.view_ref()
        if(_TOPOLOGIES.get(view)is not self or self.registry._modules is not self._modules
                or tuple(self._modules)!=tuple(self._owners)
                or any(self._modules[name]is not owner for name,owner in self._owners.items())):
            raise BasicSourceIntegrityError("plain sparse registry lost its actual appended-owner closure")
        for key,owner in self._owners.items():
            from .basic_router_layout import router_block_recipe
            recipe=router_block_recipe(self.declaration,key)
            if type(owner)is not BasicPackedOwner or owner.owner_id!=recipe.qualified_name or owner.layout!=recipe.layout:
                raise BasicSourceIntegrityError("plain recurrent owner is not its actual canonical tile")
            from .basic_router_batch import require_router_append
            borrowed=_PRIVATE_TOPOLOGIES.get(self)
            if borrowed is not None and key in borrowed[1]._owners:
                frame,original=borrowed
                if(frame not in _NAMESPACES.values()or frame.closed
                        or original._owners.get(key)is not owner or self._receipts.get(key)is not original._receipts.get(key)):
                    raise BasicSourceIntegrityError("private recurrence replaced an original borrowed tile")
                receipt=require_router_append(self._receipts.get(key),original)
            else:receipt=require_router_append(self._receipts.get(key),self)
            if receipt.owner is not owner or receipt.key!=key:raise BasicSourceIntegrityError("plain registry replaced its actual returned-owner origin")
        return self
    def owns(self,owner):
        self.require();return any(value is owner for value in self._owners.values())
    def ordered(self):
        from .basic_router_layout import router_block_address
        self.require()
        return tuple((key,self._owners[key])for key in sorted(self._owners,key=lambda key:router_block_address(self.declaration,key)[:2]))
    def append(self,receipt):
        from .basic_router_batch import require_router_append
        require_router_append(receipt,self)
        self.require();key,owner=receipt.key,receipt.owner
        if key in self._owners:
            if self._owners[key]is not owner or self._receipts[key]is not receipt:raise RuntimeError("plain topology has a foreign same-key owner")
            return
        self._owners[key]=owner;self._receipts[key]=receipt;self._modules[key]=owner
    def remove(self,receipt,restore_actor):
        from .basic_router_batch import require_router_append_retirement
        require_router_append_retirement(receipt,self,restore_actor)
        key=receipt.key
        if self._owners.get(key)is not receipt.owner:raise RuntimeError("plain topology refuses another appended owner")
        self._owners.pop(key);self._receipts.pop(key);self._modules.pop(key)


class BasicSparseSynapses(torch.nn.Module):
    def __init__(self,key,declaration,activity):
        if key is not _KEY:raise TypeError("plain sparse recurrence has no public initializer")
        super().__init__();self._declaration=declaration
        self.add_module("blocks",torch.nn.ModuleDict())
        for name in("pre_trace","post_trace","plasticity_events","decay_cycles"):
            self.register_buffer(name,activity.values["synapses."+name])
        self.training=False
        _SYNAPSES[self]=self._modules,self._buffers,self._parameters
    def recurrent(self,inputs):
        from .basic_router_runtime import current_router_route
        route=current_router_route(self)
        return route.recurrent(inputs)
    def step(self,pre,post):
        from .basic_router_batch import current_router_tick
        tick=current_router_tick()
        if tick is None or tick.route.origin.synapses is not self:raise RuntimeError("plain STDP requires its actual causal Root tick")
        return tick.route.stage_stdp(tick,pre,post)
    def stability_mean(self,prefix=None):
        # Explicitly absent in Basic; no hidden per-contact substitute.
        return 0.0
    def active_synapse_count(self):
        from .basic_router_runtime import current_router_route
        return current_router_route(self).active_synapses()
    def train(self,mode=True):
        if mode is not False:raise RuntimeError("plain recurrence learns only through actual route/tick custody")
        return super().train(False)


class BasicAssociativeSpikingRouter(torch.nn.Module):
    def __init__(self,key,birth):
        if key is not _KEY:raise TypeError("plain router has no arbitrary-owner constructor")
        require_basic_router_birth(birth);activity=birth.activity
        if activity is None:raise TypeError("plain router needs its actual complete activity initializer")
        activity.require();super().__init__()
        self.add_module("input_projection",birth.owners[0]);self.add_module("output_projection",birth.owners[1])
        self.add_module("population",activity.population)
        synapses=BasicSparseSynapses(_KEY,birth.declaration,activity);self.add_module("synapses",synapses)
        for name in("active_prefix_neurons","region_ends"):self.register_buffer(name,activity.values[name])
        self.training=False
        topology=BasicSparseTopology(_KEY,self,birth.declaration,synapses.blocks)
        _VIEWS[self]=BasicRouterOrigin(birth.declaration,*birth.owners,activity,synapses,topology,
            self._modules,self._buffers,self._parameters,weakref.ref(birth.domain))
        activity.bind_view(birth,self,synapses)
        require_basic_router_view(self)
    @property
    def idea_dim(self):return require_basic_router_view(self).declaration.idea_dim
    @property
    def neurons(self):return require_basic_router_view(self).declaration.neurons
    def route(self,idea,steps=4,learn=True,threshold_offset=0.):
        from .basic_router_runtime import run_basic_router
        return run_basic_router(self,idea,steps,learn,threshold_offset)
    def train(self,mode=True):
        if mode is not False:raise RuntimeError("plain router learning requires its actual private packed Root step")
        return super().train(False)
    def _apply(self,_fn):raise RuntimeError("plain router supports actual CPU source custody only")


def create_basic_router_view(birth):
    require_basic_router_birth(birth)
    return BasicAssociativeSpikingRouter(_KEY,birth)


def require_basic_router_route(value):
    from .basic_router_runtime import require_basic_router_route as require
    return require(value)


def router_activity_records(domain):
    """Original DATA bindings captured before any namespace RCC callback."""
    from .basic_packed_owner import _tensor_binding
    declarations=router_declarations_for_domain(domain)
    if not declarations:return ()
    result=[]
    for view in router_views(domain):
        origin=require_basic_router_view(view)
        result.append((view,origin,tuple((name,value,_tensor_binding(value),origin.input_owner._digest(value))
            for name,value in origin.activity.values.items())))
    return tuple(result)


class _PrivateRouterActivity:
    """Actual namespace COW neuron DATA; no new learned model/generator."""
    def __init__(self,frame,origin,values):
        from .basic_packed_owner import _tensor_binding
        self.frame,self.domain,self.declaration=frame,frame.private,origin.declaration
        self.policy,self.thread=frame.namespace.policy,frame.namespace.thread
        self.population,self.values,self.busy=origin.activity.population,values,False
        self._original=tuple((name,value,_tensor_binding(value)[:-1])for name,value in values.items())
    def require(self):
        from .basic_packed_owner import _tensor_binding
        frame=self.frame
        if(_NAMESPACES.get(frame.namespace)is not frame or frame.closed
                or frame.namespace.private_domain is not self.domain or self.domain._namespace is not frame.namespace
                or threading.get_ident()!=self.thread or frame.namespace.phase not in("preparing","active","closing","failed")):
            raise RuntimeError("private router activity lost its exact actual namespace")
        if tuple(self.values)!=tuple(name for name,_value,_binding in self._original):
            raise BasicSourceIntegrityError("private neuron DATA changed its original field inventory")
        for name,value,binding in self._original:
            if self.values[name]is not value or _tensor_binding(value)[:-1]!=binding:
                raise BasicSourceIntegrityError("private router replaced an actual COW activity allocation")
        return self


class _RouterNamespace:
    def __init__(self,namespace,private):
        from .basic_training_namespace import require_basic_namespace_preparation
        require_basic_namespace_preparation(namespace)
        self.namespace,self.private=namespace,private
        self.originals,self.installed,self.closed=router_activity_records(namespace.original),[],False
        _NAMESPACES[namespace]=self # Custody before the first control-copy RCC.
        for view,origin,records in self.originals:
            values={}
            for name,value,_binding,checksum in records:
                namespace.require_original()
                values[name]=namespace.controls.value(value)
                namespace.require_original()
                if origin.input_owner._digest(values[name])!=checksum:
                    raise BasicSourceIntegrityError("private router copy differs from its original pre-callback bytes")
            topology=BasicSparseTopology(_KEY,view,origin.declaration,torch.nn.ModuleDict())
            topology._owners.update(origin.topology._owners);topology._receipts.update(origin.topology._receipts)
            topology._modules.update(origin.topology._modules)
            _PRIVATE_TOPOLOGIES[topology]=self,origin.topology
            activity=_PrivateRouterActivity(self,origin,values)
            current=BasicRouterOrigin(origin.declaration,origin.input_owner,origin.output_owner,activity,
                origin.synapses,topology,origin.modules,origin.buffers,origin.parameters,weakref.ref(private))
            self.installed.append((view,origin,current)) # Before any pointer stores.
            origin.synapses._modules["blocks"]=topology.registry
            for name,value in values.items():
                if name.startswith("population."):origin.activity.population._buffers[name.split(".")[1]]=value
                elif name.startswith("synapses."):origin.synapses._buffers[name.split(".")[1]]=value
                else:view._buffers[name]=value
            _VIEWS[view]=current
            require_basic_router_view(view)
        private._nodes.clear();private._nodes.update(private._root.named_modules())


def prepare_basic_router_namespace(namespace,private):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    if namespace.private_domain is not private or private._namespace is not namespace or namespace in _NAMESPACES:
        raise TypeError("private router needs its actual unique namespace preparation")
    if not router_declarations_for_domain(namespace.original):return None
    return _RouterNamespace(namespace,private)


def retire_basic_router_namespace(namespace):
    frame=_NAMESPACES.get(namespace)
    if frame is None:return
    if(namespace.private_domain is not frame.private or frame.private._batch_snapshot is not None
            or frame.private._learning_step is not None or threading.get_ident()!=namespace.thread):
        raise RuntimeError("private router still has its actual live trial/fate")
    for view,original,current in reversed(frame.installed):
        actual=_VIEWS.get(view)
        if actual is not original and actual is not current:raise BasicSourceIntegrityError("private router retirement found another actual view writer")
        original.synapses._modules["blocks"]=original.topology.registry
        for name,value in original.activity.values.items():
            if name.startswith("population."):original.activity.population._buffers[name.split(".")[1]]=value
            elif name.startswith("synapses."):original.synapses._buffers[name.split(".")[1]]=value
            else:view._buffers[name]=value
        _VIEWS[view]=original;_TOPOLOGIES[view]=original.topology
        _PRIVATE_TOPOLOGIES.pop(current.topology,None)
        current.activity.values.clear()
    frame.installed.clear();frame.closed=True;_NAMESPACES.pop(namespace,None)


__all__=["BasicRouterBirthSource","prepare_basic_router_birth","require_basic_router_birth",
    "BasicAssociativeSpikingRouter","BasicSparseSynapses","create_basic_router_view","require_basic_router_view","router_views"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
