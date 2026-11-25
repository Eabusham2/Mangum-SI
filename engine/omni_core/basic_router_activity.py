"""Genuine LIF/per-neuron activity custody for the plain Basic router.

These are dynamic F32 neuron values/I64 counters, NOT learned floating weights
or contact strength/plasticity. Numeric LIF behavior is the existing original
LIFPopulation. The real Root route/tick beforeimage authority must mediate its
mutations; this file does not invent a standalone learner/commit/store.
"""
from __future__ import annotations

import threading
import weakref

import torch

from . import basic_tables as T
from .basic_packed_owner import _safe_bytes,BasicOwnerCleanupPending,BasicSourceIntegrityError
from .basic_activity import activity_binding
from .basic_router import require_basic_router_birth
from .basic_router_layout import router_activity_specs
from .spiking import LIFPopulation


_KEY=object()
_ACTIVITIES=weakref.WeakSet()
_ORIGINALS=weakref.WeakKeyDictionary()
_CUSTODY=set()
_LEASES=weakref.WeakKeyDictionary()
_RETIRED=weakref.WeakKeyDictionary()
_MODULES=weakref.WeakKeyDictionary()
_STATE_VIEWS=weakref.WeakKeyDictionary()
_REGION_GRANTS=weakref.WeakKeyDictionary()
_REGION_BINDINGS=weakref.WeakKeyDictionary()


def require_basic_router_activity(value):
    original=_ORIGINALS.get(value)if type(value)is BasicRouterActivity else None
    if type(value)is not BasicRouterActivity or value not in _ACTIVITIES or original is None:
        raise TypeError("plain router activity lacks its actual private allocation issuer")
    birth,domain,declaration,policy,thread,values,weak,bindings,population,sealed=original
    if(value.birth is not birth or value.domain is not domain or value.declaration is not declaration
            or value.policy is not policy or value.thread!=thread or threading.get_ident()!=thread
            or value.phase!="live"or birth.activity is not value or value.lease is not _LEASES.get(value)
            or value.values is not values or value._bindings is not bindings or sealed is None):
        raise RuntimeError("plain router activity lost its actual original custody/binding")
    if(value.population is not population or type(population)is not LIFPopulation or population.neurons!=declaration.neurons
            or population.leak!=float(declaration.leak)or population.threshold!=float(declaration.threshold)
            or population._modules or population._parameters
            or set(population._buffers)!={"membrane","spike_count"}
            or any(name.startswith("_ultra_")for name in population.__dict__)
            or getattr(population,"_native_spike_observer",None)is not None):
        raise BasicSourceIntegrityError("plain router lost the genuine original LIF/data-only population")
    if value.values is not value._values_origin or tuple(value.values)!=value._names:
        raise BasicSourceIntegrityError("plain router activity changed its actual original buffer inventory")
    actual_bindings={name:(reference,binding)for name,reference,binding in sealed}
    region=_REGION_BINDINGS.get(value)
    region_count=1 if region is None else region[0]
    for name,dtype,shape in router_activity_specs(declaration,region_count):
        tensor=values[name]
        if tensor.dtype!=(torch.float32 if dtype=="F32"else torch.int64)or tuple(tensor.shape)!=shape:
            raise BasicSourceIntegrityError("plain router DATA changed its exact declared dtype/shape")
        if name in("population.membrane","population.spike_count")and population._buffers[name.split(".")[1]]is not tensor:
            from .basic_preview import basic_preview_population_buffer
            if not basic_preview_population_buffer(value,name,population._buffers[name.split(".")[1]]):
                raise BasicSourceIntegrityError("plain LIF replaced its original actual buffer")
        reference,actual=actual_bindings[name]
        if reference()is not tensor or bindings[name]!=actual:
            raise BasicSourceIntegrityError("plain router replaced an original activity Tensor/header witness")
        if tensor.dtype==torch.float32:
            binding=activity_binding(tensor)
            if binding[:6]!=actual[:6]:raise BasicSourceIntegrityError("plain router neuron storage/geometry changed")
        else:
            if(type(tensor)is not torch.Tensor or tensor.dtype!=torch.int64 or tensor.device.type!="cpu"
                    or tensor.layout!=torch.strided or not tensor.is_contiguous()or tensor.requires_grad
                    or (tensor.untyped_storage()._cdata,tensor.data_ptr(),tuple(tensor.shape))!=actual):
                raise BasicSourceIntegrityError("plain router counter/topology DATA storage changed")
    return value


def require_retired_router_activity(value,birth):
    original=_RETIRED.get(value)if type(value)is BasicRouterActivity else None
    if(type(value)is not BasicRouterActivity or original is None or original[0]()is not birth
            or original[1]!=threading.get_ident()):
        raise TypeError("plain router activity has no exact private cleanup receipt")
    return value


class BasicRouterActivity:
    """One allocation owner retained before its first real policy callback."""
    def __init__(self,key,birth):
        if key is not _KEY:raise TypeError("plain router activity has no arbitrary-policy/default constructor")
        require_basic_router_birth(birth)
        self.birth,self.domain,self.declaration=birth,birth.domain,birth.declaration
        self.policy,self.thread=birth.domain.policy,threading.get_ident()
        self.lease,self.population,self.phase,self.busy=None,None,"preparing",False
        self.values={};self._values_origin=self.values;self._bindings={};self._names=()
        self._dropped=False
        _ACTIVITIES.add(self);_CUSTODY.add(self);T._RAM_OWNERS.add(self)
        _ORIGINALS[self]=birth,self.domain,self.declaration,self.policy,self.thread,self.values,{},self._bindings,None,None
        birth.bind_activity(self) # Actual source retains this actor BEFORE quota.
    @property
    def grant_field(self):return "lease"
    @classmethod
    def prepare(cls,birth):
        value=cls(_KEY,birth)
        try:value._initialize();return value
        except BaseException as error:
            value.phase="failed";error.retirement_owner=value
            raise
    def _initialize(self):
        self.birth.require();n=self.declaration.neurons
        constructor=LIFPopulation.__init__;step=LIFPopulation.step
        self.busy=True
        try:T._reserve(self,_safe_bytes(65536+16*n+32),"Basic plain LIF/per-neuron activity birth")
        finally:self.busy=False
        _LEASES[self]=self.lease
        self.birth.require()
        if LIFPopulation.__init__ is not constructor or LIFPopulation.step is not step:
            raise BasicSourceIntegrityError("original genuine LIF constructor changed during router admission")
        # Retain the ACTUAL original LIF object even if its initializer fails
        # after the first buffer. No shadow population or default-state import.
        self.population=object.__new__(LIFPopulation)
        before=_ORIGINALS[self];_ORIGINALS[self]=before[:8]+(self.population,None)
        if torch.get_default_dtype()!=torch.float32:raise ValueError("plain router LIF requires actual F32 defaults")
        with torch.device("cpu"):
            constructor(self.population,n,leak=self.declaration.leak,threshold=self.declaration.threshold)
        self.values["population.membrane"]=self.population.membrane
        self.values["population.spike_count"]=self.population.spike_count
        self.values["synapses.pre_trace"]=torch.zeros(n,dtype=torch.float32,device="cpu")
        self.values["synapses.post_trace"]=torch.zeros(n,dtype=torch.float32,device="cpu")
        for name in("synapses.plasticity_events","synapses.decay_cycles"):
            self.values[name]=torch.zeros((),dtype=torch.int64,device="cpu")
        self.values["active_prefix_neurons"]=torch.tensor(n,dtype=torch.int64,device="cpu")
        self.values["region_ends"]=torch.tensor([n],dtype=torch.int64,device="cpu")
        self.birth.require()
        weak=_ORIGINALS[self][6]
        for name,tensor in self.values.items():
            storage=tensor.untyped_storage()
            if storage._cdata in weak:raise BasicSourceIntegrityError("plain router activity fields alias actual storage")
            weak[storage._cdata]=storage._weak_ref()
            self._bindings[name]=(activity_binding(tensor)if tensor.dtype==torch.float32 else
                (storage._cdata,tensor.data_ptr(),tuple(tensor.shape)))
            if name not in("active_prefix_neurons","region_ends")and bool(torch.count_nonzero(tensor)):
                raise BasicSourceIntegrityError("original plain router activity did not start at exact zero")
        self._names=tuple(self.values)
        _ORIGINALS[self]=_ORIGINALS[self][:9]+(tuple((name,weakref.ref(self.values[name]),self._bindings[name])for name in self._names),)
        self.phase="live";require_basic_router_activity(self)
    def require(self):return require_basic_router_activity(self)
    def bind_view(self,birth,view,synapses):
        require_basic_router_birth(birth)
        if birth is not self.birth or self in _MODULES:raise RuntimeError("router activity already belongs to its actual view")
        fields=[]
        for path,value in self.values.items():
            if path.startswith("population."):module=self.population;name=path.split(".")[1]
            elif path.startswith("synapses."):module=synapses;name=path.split(".")[1]
            else:module=view;name=path
            if module._buffers.get(name)is not value:raise BasicSourceIntegrityError("router view did not bind its exact original activity tensor")
            fields.append((module._buffers,name,weakref.ref(value)))
        _MODULES[self]=tuple(fields)
    def close(self):
        if self in _RETIRED:self._finish_retirement();return
        if self.busy or self.thread!=threading.get_ident()or self.domain._phase not in("failed","closing","closed"):
            raise RuntimeError("plain router data retires only at its actual native-domain disposal boundary")
        self.busy=True
        try:
            original=_ORIGINALS[self];values,weak,population=original[5],original[6],original[8]
            self.phase="closing"
            if not self._dropped:
                # Include buffers of a partially returned real initializer.
                bound=_MODULES.get(self)
                if bound is not None:
                    for buffers,name,reference in bound:
                        if buffers.get(name)is reference():buffers[name]=None
                elif population is not None:
                    for name,tensor in tuple(getattr(population,"_buffers",{}).items()):
                        if tensor is not None:
                            storage=tensor.untyped_storage()
                            if storage._cdata not in weak:weak[storage._cdata]=storage._weak_ref()
                            population._buffers[name]=None
                    tensor=storage=None
                for tensor in values.values():
                    storage=tensor.untyped_storage()
                    if storage._cdata not in weak:weak[storage._cdata]=storage._weak_ref()
                tensor=storage=None
                for grant in _REGION_GRANTS.get(self,()):grant.value=None
                values.clear();original[7].clear();self._dropped=True
            for key,reference in tuple(weak.items()):
                if torch.UntypedStorage._expired(reference):
                    torch.UntypedStorage._free_weak_ref(reference);weak.pop(key)
            if weak:raise RuntimeError("plain router DATA storage alias remains live")
            for grant in reversed(_REGION_GRANTS.get(self,())):T._retire(grant)
            self.lease=_LEASES.get(self) # Restore ONLY its exact cleanup-owned field, never a read grant.
            T._retire(self)
            self.population=None;self.phase="closed"
            _RETIRED[self]=weakref.ref(original[0]),self.thread
            self._finish_retirement()
        except BaseException as error:raise BasicOwnerCleanupPending(self,error)from error
        finally:self.busy=False
    def retry_cleanup(self):self.close()
    def _finish_retirement(self):
        receipt=_RETIRED[self];birth=receipt[0]()
        if receipt[1]!=threading.get_ident():raise RuntimeError("plain router cleanup ACK has another original thread")
        if birth is not None:
            from .basic_router import retire_router_activity_binding
            retire_router_activity_binding(birth,self)
        _LEASES.pop(self,None);_MODULES.pop(self,None);_ORIGINALS.pop(self,None);_CUSTODY.discard(self)
        _REGION_GRANTS.pop(self,None);_REGION_BINDINGS.pop(self,None)


class _RestoredRegionGrant:
    """Existing activity actor retains exact pre-return extra-I64 custody."""
    def __init__(self,activity):
        self.policy,self.lease,self.value,self.grant_field=activity.policy,None,None,"lease"
        T._RAM_OWNERS.add(self)
        _REGION_GRANTS.setdefault(activity,[]).append(self)


def prepare_restored_router_activity(domain,records,guard):
    """Actual full-MSS Source may prepare only its saved region-array extent.

    All neuron/trace extents remain the original declaration. This is not
    neuron/weight growth or permission derived from a caller's DATA flags.
    """
    from .basic_native_state import require_basic_restore_guard
    from .basic_router import router_views,require_basic_router_view
    from .basic_packed_owner import _tensor_binding,_Fence
    require_basic_restore_guard(guard,domain)
    if(domain._restore_guard is not guard or domain._phase!="deferred"or domain._busy
            or domain._rng_ready or records is not guard.activity):
        raise TypeError("router DATA extent requires its actual current selected full restore Source")
    for view in router_views(domain):
        origin=require_basic_router_view(view);activity=origin.activity
        key="state.basic_router_activity."+origin.declaration.module_name+".region_ends"
        spec=records.get(key)
        if(type(spec)is not tuple or len(spec)!=4 or spec[0]!=torch.int64 or type(spec[1])is not tuple
                or len(spec[1])!=1 or type(spec[1][0])is not int
                or not 1<=spec[1][0]<=origin.declaration.neurons or spec[2]!=spec[1][0]*8):
            raise ValueError("restored router region boundaries have another actual I64 extent")
        count=spec[1][0];old=activity.values["region_ends"]
        if tuple(old.shape)==(count,):continue
        if activity in _REGION_BINDINGS:raise RuntimeError("actual router region extent cannot be recaptured/rebased")
        original=tuple((name,value,_tensor_binding(value),origin.input_owner._digest(value))for name,value in activity.values.items())
        grant=_RestoredRegionGrant(activity)
        fence=_Fence(tuple(value for _name,value,_binding,_sha in original));fence.enter();activity.busy=True
        try:
            T._reserve(grant,_safe_bytes(count*8+4096),"Basic actual restored router region I64 DATA")
            guard.require()
            for name,value,binding,digest in original:
                if(activity.values.get(name)is not value or _tensor_binding(value)!=binding
                        or origin.input_owner._digest(value)!=digest):
                    raise BasicSourceIntegrityError("router original activity changed during actual region admission")
            target=torch.empty((count,),dtype=torch.int64,device="cpu");grant.value=target
            binding=(target.untyped_storage()._cdata,target.data_ptr(),tuple(target.shape))
            activity.values["region_ends"]=target;view._buffers["region_ends"]=target
            activity._bindings["region_ends"]=binding
            before=_ORIGINALS[activity]
            sealed=tuple((name,weakref.ref(target),binding)if name=="region_ends"else(name,reference,prior)
                for name,reference,prior in before[9])
            _ORIGINALS[activity]=before[:9]+(sealed,)
            _MODULES[activity]=tuple((buffers,name,weakref.ref(target))if buffers is view._buffers and name=="region_ends"
                else(buffers,name,reference)for buffers,name,reference in _MODULES[activity])
            _REGION_BINDINGS[activity]=count,weakref.ref(target),binding
            activity.require()
        finally:activity.busy=False;fence.close()


class BasicRouterStateView:
    """Truthful status/lifecycle over actual resident neuron DATA, not a pager."""
    def __init__(self,key,domain,router):
        if key is not _KEY:raise TypeError("Basic router state view is privately issued")
        from .basic_router import require_basic_router_view
        origin=require_basic_router_view(router)
        if origin.domain()is not domain:raise TypeError("router status has another actual domain")
        self.domain,self.router,self.activity=domain,router,origin.activity
        self._policy=domain.policy;self._hot_bytes=sum(value.untyped_storage().nbytes()for value in self.activity.values.values())
        self._closed=False
        _STATE_VIEWS[self]=domain,router,self.activity,self._policy
    @property
    def resource_policy(self):return self._policy
    @resource_policy.setter
    def resource_policy(self,value):
        if value is not self._policy:raise RuntimeError("Basic resident router DATA cannot change its actual policy")
    @property
    def hot_bytes(self):return self._hot_bytes
    @hot_bytes.setter
    def hot_bytes(self,value):self._hot_bytes=_safe_bytes(value)
    def status(self):
        original=_STATE_VIEWS.get(self)
        if original is None or self.domain is not original[0]or self.router is not original[1]or self.activity is not original[2]:
            raise RuntimeError("Basic router status lost its actual original owner")
        if not self._closed:self.activity.require()
        count=0 if self._closed else sum(value.untyped_storage().nbytes()for value in self.activity.values.values())
        return{"mode":"basic-plain-resident-neuron-data","cpuHeapBytes":count,"registeredFieldOwners":0 if self._closed else 1,
            "registeredStateBytes":count,"mappedLogicalBytes":0,"mappedAllocatedBytes":0,"mappedPromisedBytes":0,
            "tileBytes":65536,"journalRamBytes":0,"mappedHotRetainedBytesEstimate":0,"mappedHotResidencyIsOsHint":False,
            "mappedBytesStillReferencedAfterClose":0,"hotTargetBytes":self._hot_bytes,"activeOperations":int(self.activity.busy),
            "rollbackJournalBytes":0,"rollbackFailureRetained":False,"checkpointWritableMapped":False,
            "closed":self._closed,"cleanup":{"scope":"actual neuron DATA; canonical weights use same NativeCorePager"}}
    def flush(self):
        if not self._closed:self.activity.require()
    def cool_to_budget(self):
        current=self.status()["cpuHeapBytes"]
        if current>self._hot_bytes:
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("Basic resident neuron DATA exceeds its actual intrinsic budget",
                {"paused":True,"recoverable":True,"memoryPressure":True,"intrinsicBytes":current,"targetBytes":self._hot_bytes})
    def close(self):
        if self._closed:return
        self.activity.close();self._closed=True


def basic_router_state_view(domain,router):return BasicRouterStateView(_KEY,domain,router)


def close_basic_router_state_views(domain):
    for value,original in tuple(_STATE_VIEWS.items()):
        if original[0]is domain:value.close()


__all__=["BasicRouterActivity","require_basic_router_activity","BasicRouterStateView","basic_router_state_view"]
