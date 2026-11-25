"""Actual plain sparse recurrence/LIF route, preadmitted activity only.

Every local timing publication goes through the existing Basic Step and its
pre-issued enclosing beforeimages. Source remains gated until the genuine
native router factory/MSS joins and new component controls are qualified.
"""
from __future__ import annotations

from contextvars import ContextVar
from contextlib import contextmanager
import math
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .basic_activity import activity_binding
from .basic_packed_owner import _BasicOutputStorage,_safe_bytes,BasicSourceIntegrityError
from . import basic_tables as T
from .basic_router import require_basic_router_view
from .basic_router_layout import router_block_address,router_block_key


_KEY=object()
_ROUTES=weakref.WeakSet()
_CURRENT=ContextVar("omni_actual_plain_router_route",default=None)
_CHILD=ContextVar("omni_actual_plain_router_projection",default=None)
_BINDINGS=weakref.WeakKeyDictionary()
_SOURCE_FENCES=weakref.WeakKeyDictionary()


def require_basic_router_route(value):
    if(type(value)is not BasicRouterRoute or value not in _ROUTES or value.retired
            or value.thread!=threading.get_ident()or require_basic_router_view(value.view)is not value.origin):
        raise TypeError("plain route has no actual original view/Step/source issuer")
    return value


def current_router_route(synapses=None):
    value=_CURRENT.get();require_basic_router_route(value)
    if synapses is not None and value.origin.synapses is not synapses:raise RuntimeError("recurrence borrowed another actual route")
    return value


def router_projection_entry(owner,step=None):
    route=_CURRENT.get()
    if route is None:return
    require_basic_router_route(route)
    if step is not route.step or _CHILD.get()is not owner or owner not in(route.origin.input_owner,route.origin.output_owner):
        raise RuntimeError("plain route cannot lend a projection/learning entry to a callback")


def enroll_router_binding(step,binding):
    route=_CURRENT.get()
    if route is None:return
    from .basic_autograd import BasicBackwardBinding,require_basic_backward_binding
    if type(binding)is not BasicBackwardBinding:raise TypeError("plain router projects through actual matrix causal bindings")
    require_basic_backward_binding(binding)
    if step is not route.step or _CHILD.get()is not binding.owner:
        raise RuntimeError("plain route binding belongs to another actual child")
    _BINDINGS[binding]=route;route.bindings.append(binding)


def retire_router_binding(binding):
    route=_BINDINGS.get(binding)
    if route is None:return
    from .basic_autograd import require_binding_retirement
    require_binding_retirement(binding)
    if all(value._closed for value in route.bindings):
        route.end_producer()
        for value in route.bindings:_BINDINGS.pop(value,None)
        route.bindings.clear()


def prepare_router_source_fence(source):
    route=_CURRENT.get()
    if route is None:return
    require_basic_router_route(route);route.require()
    owner=source._owner
    if(getattr(source,"_router_route",None)is not route and _CHILD.get()is not owner
            or owner not in route.step.owners.values()):
        raise RuntimeError("router read has no actual current projection/block role")
    values=tuple(value for actual in route.step.owners.values()for _name,value in actual._canonical())
    values+=(route.idea,)+tuple(route.origin.activity.values.values())
    from .basic_packed_owner import _Fence
    fence=_Fence(values);_SOURCE_FENCES[source]=route,fence;fence.enter()


def router_read_boundary(source):
    original=_SOURCE_FENCES.get(source)
    if original is None:return
    route=original[0];require_basic_router_route(route);route.require()
    route.step.snapshot._require_current(verify_bytes=True)


def require_router_source_retirement(source):
    original=_SOURCE_FENCES.get(source)
    if original is None:return
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    expected=source._extra_fence
    if expected is None or not expected.active:expected=original[1]
    if expected.active and _get_current_dispatch_mode()is not expected.mode:
        raise RuntimeError("router Source awaits exact nested-mode LIFO cleanup")


def close_router_source_fence(source):
    original=_SOURCE_FENCES.get(source)
    if original is not None:original[1].close();_SOURCE_FENCES.pop(source,None)


class _RouteOutput(_BasicOutputStorage):
    def __init__(self,key,route):
        if key is not _KEY or route not in _ROUTES:raise TypeError("router activity has no actual route issuer")
        super().__init__(route.origin.input_owner)
        self.route,self.policy=route,route.step.policy;T._RAM_OWNERS.add(self)
    @property
    def grant_field(self):return "lease"
    def retry_cleanup(self):
        pending=T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs:raise RuntimeError("router unknown admission retains its actual owner")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active:
            route=self.route
            if route is not None:route.retired=True;self.route=None


def router_output_pending(value):return type(value)is _RouteOutput and value in T._RAM_PENDING


class _Activity(TorchDispatchMode):
    def __init__(self,route):super().__init__();self.route=route
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        route=require_basic_router_route(self.route)
        value=func(*args,**(kwargs or {}))
        def walk(result):
            if type(result)is torch.Tensor:
                if result.untyped_storage()._cdata not in route.borrowed:route.promise.bind(result)
            elif type(result)in(tuple,list):
                for item in result:walk(item)
        walk(value);return value


class BasicRouterRoute:
    def __init__(self,key,view,idea,step,steps,learn,offset,graph):
        if key is not _KEY:raise TypeError("plain router route has no caller-issued constructor")
        self.view,self.origin=view,require_basic_router_view(view)
        self.declaration,self.step=self.origin.declaration,step
        self.idea,self.steps,self.learn,self.offset,self.graph=idea,steps,learn,offset,graph
        self.thread,self.completed_ticks,self.retired=threading.get_ident(),0,False
        self.binding=activity_binding(idea,allow_grad=graph);self.sha=step.activity_digest(idea)
        self.borrowed={idea.untyped_storage()._cdata}
        self.borrowed.update(value.untyped_storage()._cdata for value in self.origin.activity.values.values())
        self.borrowed.update(value.untyped_storage()._cdata for owner in step.owners.values()for _name,value in owner._canonical())
        self.borrowed.update(owner._window_tensor.untyped_storage()._cdata for owner in step.owners.values())
        self.projected,self.previous,self.total,self.output=None,None,None,None
        self.bindings=[]
        _ROUTES.add(self);self.promise=_RouteOutput(_KEY,self)
    def prepare(self):
        n=self.declaration.neurons
        amount=_safe_bytes(262144+self.steps*n*4*64+n*4*128+self.idea.untyped_storage().nbytes())
        self.step._admitting=True
        try:T._reserve(self.promise,amount,"Basic plain sparse router activity/causal graph envelope")
        finally:self.step._admitting=False
        self.require()
    def require(self):
        require_basic_router_route(self)
        if(activity_binding(self.idea,allow_grad=self.graph)!=self.binding or self.step.activity_digest(self.idea)!=self.sha
                or self.step.snapshot._router is None):
            raise BasicSourceIntegrityError("plain route changed its actual original idea/batch source")
        self.step.snapshot.require_original(self.step)
        return self
    def projection(self,owner,inputs):
        token=_CHILD.set(owner)
        try:
            if self.graph:return owner(inputs)
            with torch.no_grad(),owner._read_for_router(self,inputs)as source:return source.forward()
        finally:_CHILD.reset(token)
    def recurrent(self,previous):
        return _read_recurrent_activity(self,previous)
    def activity(self):return _Activity(self)
    def recurrent_projection(self,owner,padded):
        with torch.no_grad(),owner._read_for_router(self,padded)as source:return source.forward()
    def active_synapses(self):
        from .basic_ternary_codec import _group_rank
        from .basic_ternary_layout import group_bit_span
        count=0
        for _key,owner in self.origin.topology.ordered():
            for group in range(owner.layout.weights.groups):
                span=group_bit_span(owner.layout.weights,group)
                rank=_group_rank(owner._read_bytes(owner._basic_codes,span.byte_start,span.byte_count),span)
                for _index in range(span.trits):rank,digit=divmod(rank,3);count+=digit!=1
        return count
    def stage_stdp(self,tick,pre,post):
        synapses=self.origin.synapses;n=self.declaration.neurons
        with _Activity(self):old_pre=synapses.pre_trace.detach().clone();old_post=synapses.post_trace.detach().clone()
        tick.set_timing_inputs(pre,post,old_pre,old_post)
        total=0.
        for row in range((n+63)//64):
            r0=row*64;rows=min(64,n-r0)
            if not(bool(post[r0:r0+rows].ne(0).any())or bool(old_post[r0:r0+rows].ne(0).any())):continue
            for column in range((n+63)//64):
                c0=column*64;columns=min(64,n-c0)
                if not((bool(post[r0:r0+rows].ne(0).any())and bool(old_pre[c0:c0+columns].ne(0).any()))or
                        (bool(old_post[r0:r0+rows].ne(0).any())and bool(pre[c0:c0+columns].ne(0).any()))):continue
                key=router_block_key(row,column);owner=self.origin.topology._owners.get(key)
                for group in range(32):
                    with _Activity(self):
                        indices=torch.arange(group*128,(group+1)*128,dtype=torch.int64)
                        ridx=indices.div(64,rounding_mode="floor");cidx=indices.remainder(64)
                        valid=(ridx<rows)&(cidx<columns);ri=(ridx+r0).clamp_max(n-1);ci=(cidx+c0).clamp_max(n-1)
                        timing=(self.declaration.a_plus*post[ri]*old_pre[ci]-self.declaration.a_minus*old_post[ri]*pre[ci])*valid
                    if not bool(timing.ne(0).any()):continue
                    if owner is None:owner=tick.admit_block(key)
                    total+=float(timing.abs().double().sum())*self.declaration.learning_rate
                    tick.stage_group(owner,group,timing)
                    timing=indices=ridx=cidx=valid=ri=ci=None
        with _Activity(self):
            synapses.pre_trace.mul_(math.exp(-1./max(self.declaration.tau_pre,1e-3))).add_(pre)
            synapses.post_trace.mul_(math.exp(-1./max(self.declaration.tau_post,1e-3))).add_(post)
        tick.activity_written();tick.clear_timing_inputs()
        return total
    def run(self):
        self.prepare();n=self.declaration.neurons
        projected=self.projection(self.origin.input_owner,self.idea)
        with _Activity(self):
            self.projected=torch.sigmoid(projected)[0]
            self.previous=torch.zeros((n,),dtype=torch.float32);self.total=torch.zeros_like(self.previous)
        batch=self.step.snapshot._router
        update=0.
        for _ordinal in range(self.steps):
            tick=batch.prepare_tick(self)
            with tick:
                if self.learn:
                    with _Activity(self):self.origin.activity.values["active_prefix_neurons"].fill_(n)
                    tick.activity_written()
                recurrent=self.recurrent(self.previous)
                with _Activity(self):
                    current=self.projected+.35*recurrent
                    active=int(self.origin.activity.values["active_prefix_neurons"])
                    if active<n:current=current*(torch.arange(n)<active)
                    spikes,_membrane=self.origin.activity.population.step(current,threshold_offset=self.offset)
                    hard=(spikes.detach()>.5).to(torch.float32)
                tick.activity_written()
                if self.learn:update+=self.stage_stdp(tick,self.previous,hard)
                tick.publish();tick.close() # Actual visibility BEFORE the next recurrent read.
                with _Activity(self):self.previous=hard;self.total=self.total+spikes
                recurrent=current=spikes=hard=_membrane=None
        with _Activity(self):activity=(self.total/float(self.steps)).unsqueeze(0)
        raw=self.projection(self.origin.output_owner,activity)
        with _Activity(self):
            output=self.idea+.25*torch.tanh(raw)
            metrics={"spike_rate":float((self.total[:active]>0).float().mean()),"spikes":float(self.total.sum()),
                "stdp_update":update,"mean_stability":0.,"active_synapses":float(self.active_synapses())}
        self.require();self.promise.bind(output);self.output=weakref.ref(output)
        self.projected=self.previous=self.total=None
        if not self.graph:self.end_producer()
        return output,metrics
    def end_producer(self):
        self.idea=self.projected=self.previous=self.total=None
        self.promise.close()


def run_basic_router(view,idea,steps=4,learn=True,threshold_offset=0.):
    from .basic_native_factory import _OWNER_DOMAINS,require_basic_domain
    from .basic_learning import current_basic_learning_step,basic_packed_online_step
    origin=require_basic_router_view(view);domain=require_basic_domain(_OWNER_DOMAINS.get(origin.input_owner))
    if(type(steps)not in(int,float)or not math.isfinite(steps)or type(learn)is not bool
            or type(threshold_offset)not in(int,float)or not math.isfinite(threshold_offset)):
        raise ValueError("plain route needs exact finite ticks/learning/threshold controls")
    steps=max(1,int(steps))
    if type(idea)is not torch.Tensor:raise TypeError("plain route needs its actual CPU idea")
    if idea.ndim==1:idea=idea.unsqueeze(0)
    if tuple(idea.shape)!=(1,origin.declaration.idea_dim):raise ValueError("plain route expects one actual idea")
    from .basic_preview import maybe_basic_preview_route
    operational=maybe_basic_preview_route(view,idea,steps,learn,float(threshold_offset))
    if operational is not NotImplemented:return operational
    current=current_basic_learning_step(origin.input_owner)
    graph=current is not None and torch.is_grad_enabled()
    if current is None:
        if torch.is_grad_enabled():raise RuntimeError("plain inference route requires no_grad or actual Basic causal Step")
        with basic_packed_online_step((domain.root,),learning_rate=origin.declaration.learning_rate)as step:
            return _run(view,idea,step,steps,learn,float(threshold_offset),False)
    return _run(view,idea,current,steps,learn,float(threshold_offset),graph)


def _read_recurrent_activity(actor,previous):
    actor.require();n=actor.declaration.neurons
    with actor.activity():result=torch.zeros((n,),dtype=torch.float32)
    for key,owner in actor.origin.topology.ordered():
        _r,_c,r0,c0,rows,columns=router_block_address(actor.declaration,key)
        with actor.activity():
            padded=torch.zeros((1,64),dtype=torch.float32)
            padded[0,:columns].copy_(previous[c0:c0+columns])
        block=actor.recurrent_projection(owner,padded)
        with actor.activity():result[r0:r0+rows].add_(block[0,:rows])
        block=padded=None
    return result


def _run_read_activity(actor,view,idea,steps,offset):
    """Same existing sparse/LIF/readout math for an ACTUAL no-Step actor."""
    from .basic_preview import require_basic_read_activity_actor
    require_basic_read_activity_actor(actor,view,idea);actor.require()
    n=actor.declaration.neurons
    projected=actor.project(actor.origin.input_owner,idea)
    with actor.activity():
        projected=torch.sigmoid(projected)[0]
        previous=torch.zeros((n,),dtype=torch.float32);total=torch.zeros_like(previous)
    for _ordinal in range(steps):
        recurrent=_read_recurrent_activity(actor,previous)
        with actor.activity():
            current=projected+.35*recurrent
            active=int(actor.values["active_prefix_neurons"])
            if active<n:current=current*(torch.arange(n)<active)
            spikes,membrane=actor.population.step(current,threshold_offset=offset)
            hard=(spikes.detach()>.5).to(torch.float32)
            previous=hard;total=total+spikes
        actor.note_activity()
        recurrent=current=spikes=hard=membrane=None
    with actor.activity():activity=(total/float(steps)).unsqueeze(0)
    raw=actor.project(actor.origin.output_owner,activity)
    active_synapses=actor.active_synapses() # Genuine read Source must not sit below an outer tracker.
    with actor.activity():
        output=idea+.25*torch.tanh(raw)
        metrics={"spike_rate":float((total[:active]>0).float().mean()),"spikes":float(total.sum()),
            "stdp_update":0.,"mean_stability":0.,"active_synapses":float(active_synapses)}
    actor.require();actor.finish(output)
    return output,metrics


def _run(view,idea,step,steps,learn,offset,graph):
    if _CURRENT.get()is not None:raise RuntimeError("plain router cannot recursively borrow a route")
    route=BasicRouterRoute(_KEY,view,idea,step,steps,learn,offset,graph)
    token=_CURRENT.set(route)
    try:return route.run()
    except BaseException as error:
        step.mark_failed();route.end_producer();error.retirement_owner=route
        raise
    finally:_CURRENT.reset(token)
