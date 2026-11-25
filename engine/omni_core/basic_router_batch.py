"""Router participants in the SAME Basic batch beforeimage/journal/RNG fate.

Original bytes, RNG and neuron activity are never rebased. Privately issued
tick receipts advance only this actor's current recurrent frontier; causal
projection bindings keep their actual original per-owner epochs. No receipt
here is a durable MSS/Brain commit, imported flag or independent optimizer.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import hashlib
from itertools import repeat
import threading
import weakref

import torch
from torch.autograd.graph import increment_version

from .basic_packed_owner import BasicOwnerCleanupPending,BasicSourceIntegrityError,_Fence,_tensor_binding,_safe_bytes
from .basic_router_layout import router_block_address,router_block_recipe


_KEY=object()
_BATCHES,_TICKS,_RECEIPTS,_SOURCES=(weakref.WeakSet()for _ in range(4))
_CURRENT=ContextVar("omni_actual_basic_router_tick",default=None)
_CUSTODY=set()
_TIMING_GROUPS=weakref.WeakKeyDictionary()
_APPENDS,_BLOCK_BIRTHS,_BLOCK_RETURNS=(weakref.WeakSet()for _ in range(3))
_RETURNED=weakref.WeakKeyDictionary()
_TIMING_INPUTS=weakref.WeakKeyDictionary()
_APPEND_ORIGINS=weakref.WeakKeyDictionary()
_PREFIX_RETIRED=weakref.WeakKeyDictionary()
_MEMORY_RETURNS=weakref.WeakKeyDictionary()
_MEMORY_RETIREMENTS=weakref.WeakKeyDictionary()


def router_batch_for(snapshot):
    value=getattr(snapshot,"_router",None)
    if value is None:return None
    if type(value)is not BasicRouterBatch or value not in _BATCHES or value.snapshot is not snapshot:
        raise TypeError("router beforeimages have another actual enclosing Basic snapshot")
    return value


def prepare_router_batch(snapshot):
    from .basic_native_factory import _COMPONENT_ORIGINS
    origin=_COMPONENT_ORIGINS.get(snapshot.domain)
    if origin is None:return None
    from .basic_router import router_declarations_for_domain
    if not router_declarations_for_domain(snapshot.domain):return None
    return BasicRouterBatch(_KEY,snapshot)


def current_router_tick(step=None):
    value=_CURRENT.get()
    if value is None:return None
    if(type(value)is not BasicRouterTick or value not in _TICKS or value.closed
            or step is not None and value.step is not step):
        raise RuntimeError("router tick has no actual current private batch actor")
    return value


def require_router_proposal(value,owner):
    if type(value)is not BasicRouterProposalSource or value not in _SOURCES or value.owner is not owner:
        raise TypeError("plain STDP proposal has no actual timing-source issuer")
    value.tick.require(planning=True)
    return value


def require_router_block_birth(value,owner):
    if type(value)is not BasicRouterBlockBirth or value not in _BLOCK_BIRTHS:
        raise TypeError("recurrent zero birth has no actual Root append issuer")
    value.bind(owner);return value


def require_router_tick_receipt(value,snapshot):
    if type(value)is not BasicRouterTickReceipt or value not in _RECEIPTS:
        raise TypeError("router local frontier has no actual private receipt issuer")
    return value.require(snapshot)


def _sync_current_owner_frontier(snapshot):
    """Only actual typed append/removal callers advance both family views."""
    owners=tuple(snapshot.domain._owners.items())
    if snapshot._router is not None:snapshot._router.current_owners=owners
    if snapshot._memory is not None:snapshot._memory.current_owners=owners
    if snapshot._growth is not None:snapshot._growth.current_owners=owners
    if snapshot._controls is not None:snapshot._controls.current_owners=owners
    if snapshot._regional_activity is not None:snapshot._regional_activity.current_owners=owners


def append_basic_substrate_owner(batch,source):
    """Closed actual memory birth -> SAME Domain/Step/pager/Root claims."""
    from .basic_substrate import BasicSubstrateBirth,require_basic_substrate_batch,basic_substrate_module_root
    require_basic_substrate_batch(batch);batch.ensure()
    if(type(source)is not BasicSubstrateBirth or source.batch is not batch or source not in batch.appended
            or source.domain is not batch.domain):raise TypeError("memory append has another actual source/batch")
    snapshot,step,domain=batch.snapshot,batch.step,batch.domain
    from .basic_packed_owner import BasicPackedOwner
    if source.owner is not None:
        returned=_MEMORY_RETURNS.get(source)
        if returned is not source.owner:raise BasicOwnerCleanupPending(source,RuntimeError("memory retains original partial constructor"))
        owner=returned
    else:
        from .basic_learning import reserve_basic_owner_append
        reserve_basic_owner_append(step, source)
        step._admitting=True
        try:
            with snapshot.pager.construction(from_checkpoint=False):
                owner=BasicPackedOwner(source.declaration.layout,policy=domain.policy,
                    owner_id=source.declaration.qualified_name,kernel_directory=domain.kernel_directory,birth_source=source)
                _MEMORY_RETURNS[source]=owner # ONLY real initializer RETURN.
        finally:step._admitting=False
    if source.owner is not owner or not source.complete:raise BasicSourceIntegrityError("memory append lost its actual initialized canonical row")
    name=owner.owner_id;root=basic_substrate_module_root(batch.memory)
    branch="vectors"if source.role=="vector"else"edges"if source.role=="edge"else None
    if branch is None:raise TypeError("memory birth has another closed canonical owner role")
    registry=root._modules[branch]._modules["blocks"];key=str(source.index)
    previous=registry._modules.get(key)
    if previous is not None and previous is not owner:raise RuntimeError("memory append refuses foreign registry pointer")
    registry._modules[key]=owner;domain._owners[name]=owner;domain._nodes[name]=owner
    snapshot.pager.bind_names((("",domain._root),))
    with snapshot.pager._lock,owner._claim_lock:
        if owner not in snapshot._states:
            snapshot._states[owner]=owner._canonical_state;snapshot._expected_states[owner]=owner._canonical_state
            snapshot._metadata[owner]=owner._metadata()[:-2]
            snapshot._expected_bindings[owner]=tuple((key,_tensor_binding(value))for key,value in owner._canonical())
            snapshot._pins[owner]=snapshot.pager.pin_cpu_source(owner,expected_name=name,expected_policy=domain.policy)
            snapshot._claims.append(owner)
        owner._basic_learning_step=step;owner._phase="basic-learning"
    step.owners[name]=owner;step.controller.owners[name]=owner;step.controller.names[id(owner)]=name
    from .basic_native_factory import _OWNER_DOMAINS
    _OWNER_DOMAINS[owner]=domain
    batch.record_append(source,owner);source.registered=True
    _sync_current_owner_frontier(snapshot)
    return owner


def retire_basic_substrate_owner(batch,source,actor):
    from .basic_substrate import require_basic_substrate_batch,basic_substrate_module_root
    from .basic_batch_snapshot import _RESTORES
    require_basic_substrate_batch(batch)
    if actor not in _RESTORES or batch.snapshot._restoration is not actor or source not in batch.appended:
        raise TypeError("memory removal is not actual enclosing OLD-root restoration")
    previous=_MEMORY_RETIREMENTS.get(source)
    if previous not in(None,actor):raise RuntimeError("memory owner retirement belongs to another actual Root actor")
    _MEMORY_RETIREMENTS[source]=actor;source.retirement_actor=actor
    owner=source.owner
    if owner is None:source.close();return
    if owner._active_source is not None or owner._active_update is not None:
        raise BasicOwnerCleanupPending(source,RuntimeError("memory child retains its actual read/update"))
    snapshot,step,domain=batch.snapshot,batch.step,batch.domain
    pin=snapshot._pins.get(owner)
    if pin is not None:pin.close();snapshot._pins.pop(owner,None)
    with owner._claim_lock:
        bound=owner.__dict__.get("_basic_learning_step")
        if bound not in(None,step):raise RuntimeError("memory retirement refuses foreign learning claim")
        if bound is step:owner.__dict__.pop("_basic_learning_step");owner._phase="idle"
    owner.close()
    root=basic_substrate_module_root(batch.memory);branch="vectors"if source.role=="vector"else"edges"
    registry=root._modules[branch]._modules["blocks"]
    if registry._modules.get(str(source.index))is owner:registry._modules.pop(str(source.index))
    for mapping in(domain._owners,domain._nodes,step.owners,step.controller.owners):
        if mapping.get(owner.owner_id)is owner:mapping.pop(owner.owner_id)
        elif mapping.get(owner.owner_id)is not None:raise RuntimeError("memory retirement has a foreign same-name pointer")
    step.controller.names.pop(id(owner),None)
    for mapping in(snapshot._states,snapshot._metadata,snapshot._expected_states,snapshot._expected_bindings):mapping.pop(owner,None)
    if owner in snapshot._claims:snapshot._claims.remove(owner)
    if owner in domain._children:domain._children.remove(owner)
    source.close();_MEMORY_RETURNS.pop(source,None)
    _sync_current_owner_frontier(snapshot)


def require_router_append(value,topology):
    from .basic_router import BasicRestoredRouterBlock,require_restored_router_block
    if type(value)is BasicRestoredRouterBlock:return require_restored_router_block(value,topology)
    original=_APPEND_ORIGINS.get(value)if type(value)is BasicRouterAppend else None
    if(type(value)is not BasicRouterAppend or value not in _APPENDS or value.topology is not topology
            or original is None or value.tick is not original[0]or value.topology is not original[1]
            or value.key!=original[2]or value.recipe is not original[3]or value.source is not original[4]
            or value.owner is None or _RETURNED.get(value.source)is not value.owner):
        raise TypeError("sparse append has no actual initializer-return Root receipt")
    return value


def require_router_append_retirement(value,topology,actor):
    require_router_append(value,topology)
    from .basic_batch_snapshot import _RESTORES
    if actor not in _RESTORES or value.tick.snapshot._restoration is not actor:
        raise TypeError("sparse removal is not the enclosing actual OLD-root restoration")
    return value


@contextmanager
def router_quota_boundary(step):
    tick=current_router_tick(step)
    if tick is None:yield;return
    with tick.callback():yield


class BasicRouterBatch:
    """Original activation DATA images join existing U8 RAM/disk rollback."""
    def __init__(self,key,snapshot):
        if key is not _KEY:raise TypeError("router snapshot participant is private")
        from .basic_router import router_views,require_basic_router_view
        self.snapshot,self.domain,self.thread=snapshot,snapshot.domain,threading.get_ident()
        self.views=router_views(self.domain)
        self.original_owners=snapshot.owners
        self.current_owners=self.original_owners
        self.images=[];self.expected={};self.before={};self.pending=None;self.last=None
        self.appended=[];self.closed=False;self._nonce=object()
        _BATCHES.add(self);_CUSTODY.add(self)
        snapshot._router=self # Custody before even a partial capture can fail.
        for view in self.views:
            origin=require_basic_router_view(view);activity=origin.activity;activity.require()
            owner=origin.input_owner
            for name,value in activity.values.items():
                alias=value.reshape(-1).view(torch.uint8)
                key="router-activity:"+origin.declaration.module_name+":"+name
                binding,digest=_tensor_binding(alias),owner._digest(alias)
                self.images.append((owner,key,value,alias,binding,digest))
                self.expected[key]=binding,digest
                self.before[key]=binding,digest
        self.images=tuple(self.images)
        self.byte_count=sum(alias.numel()for _owner,_key,_value,alias,_binding,_sha in self.images)

    def require(self,*,verify_bytes=False):
        from .basic_router import router_views,require_basic_router_view
        if(self not in _BATCHES or self.closed or self.snapshot._router is not self
                or self.snapshot.domain is not self.domain or threading.get_ident()!=self.thread):
            raise RuntimeError("plain router beforeimages lost their original batch/thread")
        actual=router_views(self.domain)
        if len(actual)!=len(self.views)or any(a is not b for a,b in zip(actual,self.views)):
            raise BasicSourceIntegrityError("router actual original view inventory changed")
        for view in self.views:require_basic_router_view(view).activity.require()
        for owner,key,value,alias,_original,_digest in self.images:
            expected,checksum=self.expected[key]
            if(_tensor_binding(alias)!=expected or alias.untyped_storage()._cdata!=value.untyped_storage()._cdata
                    or verify_bytes and owner._digest(alias)!=checksum):
                raise BasicSourceIntegrityError("router original/privately recorded activity frontier changed")
        return self

    def require_cleanup_current(self,*,verify_bytes=False):
        from .basic_router import require_basic_router_view
        if(self not in _BATCHES or not self.closed or self.snapshot._router is not self
                or self.snapshot._fate not in("accepted","aborted")or self.snapshot.phase!="closing"
                or self.domain._batch_snapshot is not self.snapshot or threading.get_ident()!=self.thread):
            raise RuntimeError("router final verification has no actual private closed-cleanup receipt")
        for view in self.views:
            origin=require_basic_router_view(view)
            for name,value in origin.activity.values.items():
                key="router-activity:"+origin.declaration.module_name+":"+name
                binding,digest=self.expected[key]
                if _tensor_binding(value)!=binding or verify_bytes and origin.input_owner._digest(value)!=digest:
                    raise BasicSourceIntegrityError("router published DATA changed during exact cleanup callbacks")
        return self

    @contextmanager
    def callback(self):
        self.require(verify_bytes=True)
        fence=_Fence(tuple(value for _owner,_key,value,_alias,_binding,_sha in self.images));fence.enter()
        try:yield;self.require(verify_bytes=True)
        finally:fence.close()

    def image_entries(self):
        return tuple((owner,key,alias,digest)for owner,key,_value,alias,_binding,digest in self.images)

    def current_inventory(self):
        return self.current_owners

    def record_append(self,receipt):
        require_router_append(receipt,receipt.topology)
        if receipt.tick.batch is not self:raise TypeError("new sparse owner has another Root batch")
        _sync_current_owner_frontier(self.snapshot)
        self.appended.append(receipt)

    def restore_appended(self,actor):
        source=self.snapshot
        for receipt in reversed(self.appended):
            owner=receipt.owner
            if receipt.retirement_actor not in(None,actor):raise RuntimeError("sparse retirement belongs to another Root actor")
            receipt.retirement_actor=actor
            if owner._active_source is not None or owner._active_update is not None:
                raise BasicOwnerCleanupPending(self,RuntimeError("appended owner still has real read/update custody"))
            pin=source._pins.get(owner)
            if pin is not None:pin.close();source._pins.pop(owner,None)
            with owner._claim_lock:
                bound=owner.__dict__.get("_basic_learning_step")
                if bound not in(None,source._step):raise RuntimeError("Root removal refuses another actual learning owner")
                if not owner._closed:
                    owner.__dict__.pop("_basic_learning_step",None);owner._phase="idle"if owner._phase!="closing"else"closing"
            owner.close()
            if receipt.key in receipt.topology._owners:receipt.topology.remove(receipt,actor)
            for mapping in(self.domain._owners,self.domain._nodes,source._step.owners,source._step.controller.owners):
                current=mapping.get(owner.owner_id)
                if current is not None and current is not owner:raise RuntimeError("Root removal found a foreign same-name owner")
                if current is owner:mapping.pop(owner.owner_id)
            source._step.controller.names.pop(id(owner),None)
            if owner in self.domain._children:self.domain._children.remove(owner)
            for mapping in(source._states,source._metadata,source._expected_states,source._expected_bindings):mapping.pop(owner,None)
            if owner in source._claims:source._claims.remove(owner)
        self.appended.clear();_sync_current_owner_frontier(source)

    def abort_partial_appends(self,actor):
        from .basic_batch_snapshot import _RESTORES
        if actor not in _RESTORES or self.snapshot._restoration is not actor:
            raise TypeError("partial sparse birth has no actual enclosing restoration actor")
        if self.pending is None:return
        for receipt in reversed(self.pending.appended):
            if receipt.registered or receipt in self.appended:continue
            owner=receipt.owner
            if owner is not None:
                if receipt.retirement_actor not in(None,actor):raise RuntimeError("partial sparse retirement has another actual Root actor")
                receipt.retirement_actor=actor
                if owner._active_source is not None or owner._active_update is not None:
                    raise BasicOwnerCleanupPending(receipt,RuntimeError("partial sparse birth retains its real child operation"))
                pin=self.snapshot._pins.get(owner)
                if pin is not None:pin.close();self.snapshot._pins.pop(owner,None)
                with owner._claim_lock:
                    bound=owner.__dict__.get("_basic_learning_step")
                    if bound not in(None,self.snapshot._step):raise RuntimeError("partial append owns a foreign learning marker")
                    if bound is self.snapshot._step:owner.__dict__.pop("_basic_learning_step");owner._phase="idle"
                owner.close()
                # Remove only already-written pointer stores of THIS append.
                name=receipt.recipe.qualified_name
                for mapping in(self.domain._owners,self.domain._nodes):
                    actual=mapping.get(name)
                    if actual is not None and actual is not owner:raise RuntimeError("partial append refuses a foreign same-name pointer")
                    if actual is owner:mapping.pop(name)
                if receipt.topology._owners.get(receipt.key)is owner:
                    receipt.topology._owners.pop(receipt.key);receipt.topology._receipts.pop(receipt.key,None)
                    receipt.topology._modules.pop(receipt.key,None)
                if owner in self.domain._children:self.domain._children.remove(owner)
                for mapping in(self.snapshot._states,self.snapshot._metadata,self.snapshot._expected_states,self.snapshot._expected_bindings):mapping.pop(owner,None)
                if owner in self.snapshot._claims:self.snapshot._claims.remove(owner)
                self.snapshot._step.owners.pop(name,None)
                self.snapshot._step.controller.owners.pop(name,None);self.snapshot._step.controller.names.pop(id(owner),None)
            receipt.aborted=True
        _sync_current_owner_frontier(self.snapshot)

    def saved_activity(self):
        self.require(verify_bytes=True)
        return {"state.basic_router_activity."+key[len("router-activity:"):].replace(":","."):value
            for _owner,key,value,_alias,_binding,_digest in self.images}

    def allow_projection_callback(self,binding):
        from .basic_router import require_basic_router_view
        if(binding.step is not self.snapshot._step or binding.source is not self.snapshot.source_token
                or binding.owner._canonical_state is not binding.owner_state):return False
        return any(binding.owner in(require_basic_router_view(view).input_owner,require_basic_router_view(view).output_owner)
            and self.snapshot._expected_states[binding.owner]is binding.owner_state for view in self.views)

    def require_original(self,step):
        if self.pending is not None:self.pending.require_custody()
        if(step is not self.snapshot._step or step.source_token is not self.snapshot.source_token
                or self.domain._learning_head is not(self.snapshot._local_head or self.snapshot._before_head)):
            raise BasicSourceIntegrityError("router graph lost its actual original/current frontier lineage")
        self.snapshot._require_prefix_frontier()

    def is_original(self):
        return not self.appended and self.expected==self.before and self.last is None

    def image_digest(self,owner,key):
        return next(digest for actual,name,_value,_alias,_binding,digest in self.images if actual is owner and name==key)

    def add_ram_images(self):
        source=self.snapshot
        with torch.no_grad():
            for owner,key,_value,alias,_binding,digest in self.images:
                copied=alias.clone()
                if owner._digest(copied)!=digest:raise BasicSourceIntegrityError("router activation beforeimage differs from its original bytes")
                source._before[owner]+=((key,copied),)

    def disk_tensors(self):
        return {"router."+key:alias for _owner,key,_value,alias,_binding,_digest in self.images}

    def restore_activity(self,reader):
        source=self.snapshot
        for owner,key,_value,target,_binding,digest in self.images:
            current=_tensor_binding(target)
            source._restoration.target=owner,key,target,current,digest
            if reader is None:
                before=dict(source._before[owner])[key]
                chunks=((start,bytes(owner._read_bytes(before,start,min(65536,before.numel()-start))))
                    for start in range(0,before.numel(),65536))
            else:
                spec=reader.specs["router."+key]
                if spec.dtype!=torch.uint8 or spec.shape!=tuple(target.shape):raise BasicSourceIntegrityError("router activation beforeimage geometry changed")
                def disk_chunks(spec=spec):
                    source._file.seek(spec.offset)
                    for start in range(0,spec.byte_count,65536):
                        count=min(65536,spec.byte_count-start)
                        if source._file.readinto(memoryview(source._window)[:count])!=count:raise BasicSourceIntegrityError("router activity beforeimage truncated")
                        yield start,bytes(memoryview(source._window)[:count])
                chunks=disk_chunks()
            for start,block in chunks:ctypes.memmove(target.data_ptr()+start,block,len(block))
            if owner._digest(target)!=digest:raise BasicSourceIntegrityError("router original activity failed exact restoration")
            increment_version(target)
            self.expected[key]=_tensor_binding(target),digest
            source._restoration.target=None
        self.last=None

    def note_restored_activity(self,owner,key,target,digest):
        actual=next((alias for h,name,_v,alias,_b,_d in self.images if h is owner and name==key),None)
        if actual is None:return False
        if actual is not target or owner._digest(actual)!=digest:raise BasicSourceIntegrityError("router restore changed its actual original target")
        self.expected[key]=_tensor_binding(actual),digest
        return True

    def finish_restore(self,actor):
        from .basic_batch_snapshot import _RESTORES
        if actor not in _RESTORES or self.snapshot._restoration is not actor:
            raise TypeError("router abort lacks actual enclosing restoration authority")
        if self.pending is not None:
            if any(not tx._closed for tx,_token in self.pending.step._proposals):raise RuntimeError("router original children still require exact cleanup")
            self.pending.closed=True;self.pending.phase="root-restored";_CUSTODY.discard(self.pending)
            self.pending=None
        self.last=None

    def prepare_tick(self,route):
        self.snapshot._require_host();self.require(verify_bytes=True)
        if self.pending is not None:raise RuntimeError("router retains its original unresolved tick")
        value=BasicRouterTick(_KEY,self,route)
        self.pending=value
        return value

    def record_activity(self,tick):
        if self.pending is not tick or tick not in _TICKS:raise RuntimeError("router DATA update lacks its actual tick")
        self.expected={key:(_tensor_binding(alias),owner._digest(alias))
            for owner,key,_value,alias,_binding,_sha in self.images}

    def clear_attention_activity(self,step):
        """Explicit activity-only reset beneath this SAME actual Root OLD."""
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step)
        if step is not self.snapshot._step or step.snapshot is not self.snapshot or step.phase!="collecting":
            raise RuntimeError("Basic attention reset requires its actual collecting Root")
        step.require_compute_entry(next(iter(step.owners.values())))
        self.require(verify_bytes=True)
        if self.pending is not None:raise RuntimeError("Basic attention cannot clear an unresolved causal tick")
        with torch.no_grad():
            for _owner,key,value,_alias,_binding,_sha in self.images:
                if key.rsplit(":",1)[-1] in ("population.membrane","population.spike_count","synapses.pre_trace","synapses.post_trace"):
                    value.zero_()
        self.expected={key:(_tensor_binding(alias),owner._digest(alias))
            for owner,key,_value,alias,_binding,_sha in self.images}
        self.require(verify_bytes=True)

    def publication_before(self,step):
        self.require_original(step)
        return(self.domain._learning_head,self.domain._expected_rng,self.snapshot._rng_after,self.snapshot._rng_after_binding)

    def prepare_head(self,publication,head):
        from .basic_batch_snapshot import _PUBLICATIONS
        if(publication not in _PUBLICATIONS or publication.source is not self.snapshot
                or publication.step is not self.snapshot._step or publication.token is not self.snapshot.source_token
                or publication is not self.snapshot._publication or head[0]!=publication.before_head[0]+1):
            raise RuntimeError("router predecessor cannot authorize another local head")
        ordinal=0 if self.pending is None else self.pending.ordinal
        return BasicRouterTickReceipt(_KEY,self,publication,head,ordinal)

    def acknowledge_head(self,publication,receipt):
        if(receipt not in _RECEIPTS or receipt.batch is not self or receipt.publication is not publication
                or receipt.head is not publication.head or self.domain._learning_head is not receipt.head
                or self.snapshot._local_head is not receipt.head):
            raise BasicSourceIntegrityError("router actual local head lost its preallocated private receipt")
        self.last=receipt
        self.snapshot._prefix_receipt=receipt

    def require_prefix(self,publication,receipt):
        receipt.require(self.snapshot)
        if(publication is not receipt.publication or self.pending is None or self.pending.receipt is not receipt
                or any(not tx._closed for tx,_token in self.snapshot._step._proposals)):
            raise RuntimeError("router prefix cleanup lacks exact known child retirement")

    def verify_outer_head(self,head):
        self.require(verify_bytes=True)
        if self.snapshot._prefix_receipt is None or head is not self.domain._learning_head:return False
        self.snapshot._require_prefix_frontier()
        return head is self.snapshot._local_head

    def close(self):
        if self.closed:return
        if self.pending is not None:raise BasicOwnerCleanupPending(self,RuntimeError("router tick still owns its exact beforeimage fate"))
        if self.snapshot._fate is None:raise RuntimeError("router activity beforeimages await actual enclosing fate")
        self.images=();self.before.clear();self.closed=True;_CUSTODY.discard(self)


class BasicRouterTickReceipt:
    """Fixed LOCAL next-tick visibility, not durable/root completion."""
    def __init__(self,key,batch,publication,head,ordinal):
        if key is not _KEY:raise TypeError("router receipt has no public issuer")
        self.batch,self.token,self.head,self.ordinal=batch,batch._nonce,head,ordinal
        self.publication=publication
        self.source_token=batch.snapshot.source_token
        _RECEIPTS.add(self)
    def require(self,snapshot):
        if(self not in _RECEIPTS or self.batch not in _BATCHES or self.batch.snapshot is not snapshot or self.token is not self.batch._nonce
                or self.source_token is not snapshot.source_token or snapshot._prefix_receipt is not self
                or self.head is not snapshot.domain._learning_head
                or self.head is not snapshot._local_head):
            raise RuntimeError("router next-tick receipt is not this actual current local frontier")
        return self


class BasicRouterTick:
    """One causal LIF/STDP tick retained across its genuine publication fate."""
    def __init__(self,key,batch,route):
        if key is not _KEY:raise TypeError("router tick has no public constructor")
        from .basic_router import require_basic_router_route
        require_basic_router_route(route)
        self.batch,self.snapshot,self.route,self.step=batch,batch.snapshot,route,route.step
        if self.step.snapshot is not self.snapshot:raise RuntimeError("router route belongs to another existing batch")
        self.ordinal=route.completed_ticks+1
        self.phase,self.closed,self.receipt="preparing",False,None
        self.before_head,self.before_rng=batch.domain._learning_head,batch.domain._expected_rng
        self.before_activity=dict(batch.expected)
        self.before_states=dict(self.snapshot._expected_states)
        self.rows=set();self.appended=[];self._token=None
        _TICKS.add(self);_CUSTODY.add(self)
    def require(self,*,planning=False):
        self.require_custody()
        if(self.step._closed or self.step._closing or self.step._admitting or self.step._failed
                or _CURRENT.get()is not self
                or planning and self.phase!="planning"):
            raise RuntimeError("router local timing has no exact active tick source")
        return self
    def require_custody(self):
        if(self not in _TICKS or self.closed or self.batch.pending is not self or self.snapshot._step is not self.step
                or threading.get_ident()!=self.batch.thread
                ):
            raise RuntimeError("router tick lost its actual original custody")
        return self
    def __enter__(self):
        if _CURRENT.get()is not None:raise RuntimeError("router ticks cannot recursively borrow one another")
        self._token=_CURRENT.set(self);self.phase="activity";return self
    def __exit__(self,kind,error,traceback):
        _CURRENT.reset(self._token);self._token=None
        if error is not None:self.step.mark_failed()
    def activity_written(self):
        self.require();self.batch.record_activity(self)
    def require_controller(self,controller,action,owner=None):
        self.require()
        if controller is not self.step.controller or self.phase not in("activity","staging","planning","applying"):
            raise RuntimeError("router timing borrowed another original logical journal")
        if owner is not None and self.step.owners.get(owner.owner_id)is not owner:
            raise RuntimeError("router timing has another actual admitted block owner")
    def require_owner(self,owner):
        from .basic_router import require_basic_router_view
        origin=require_basic_router_view(self.route.view)
        if not origin.topology.owns(owner):raise TypeError("plain local timing cannot mutate a projection/foreign owner")
    def admit_block(self,key):
        self.require()
        from .basic_router import require_basic_router_view
        topology=require_basic_router_view(self.route.view).topology
        topology.require()
        if key in topology._owners:return topology._owners[key]
        receipt=BasicRouterAppend(_KEY,self,topology,key)
        self.appended.append(receipt) # Strong Root custody BEFORE first owner callback.
        return receipt.admit()
    def require_timing_group(self,owner,stream,group,gradient):
        self.require();self.require_owner(owner)
        self.check_timing_group(owner,stream,group,gradient)
    def check_timing_group(self,owner,stream,group,gradient):
        self.require_custody()
        original=_TIMING_GROUPS.get(self)
        if(original is None or stream!="weights"or original[0]is not owner or original[1]!=group or original[2]is not gradient
                or _tensor_binding(gradient)!=original[3]or self.step.activity_digest(gradient)!=original[4]):
            raise BasicSourceIntegrityError("plain STDP journal lost its original actual emitted timing group")
    @contextmanager
    def callback(self):
        original=_TIMING_GROUPS.get(self)
        self.batch.require(verify_bytes=True)
        self.check_timing_inputs()
        if original is None:yield;self.batch.require(verify_bytes=True);self.check_timing_inputs();return
        owner,group,value,_binding,_sha=original
        self.check_timing_group(owner,"weights",group,value)
        fence=_Fence((value,));fence.enter()
        try:yield;self.check_timing_group(owner,"weights",group,value);self.batch.require(verify_bytes=True);self.check_timing_inputs()
        finally:fence.close()
    def set_timing_inputs(self,*values):
        self.require()
        if self in _TIMING_INPUTS:raise RuntimeError("router retains its original timing source")
        _TIMING_INPUTS[self]=tuple((v,_tensor_binding(v),self.step.activity_digest(v))for v in values)
    def check_timing_inputs(self):
        self.require_custody()
        for value,binding,digest in _TIMING_INPUTS.get(self,()):
            if _tensor_binding(value)!=binding or self.step.activity_digest(value)!=digest:
                raise BasicSourceIntegrityError("plain STDP original pre/post trace/spike source changed in callback")
    def clear_timing_inputs(self):
        self.check_timing_inputs();_TIMING_INPUTS.pop(self,None)
    def stage_group(self,owner,group,timing):
        self.require();self.require_owner(owner);self.phase="staging"
        if not self.step.parameter_updates_enabled(owner): return
        gradient=-timing
        _TIMING_GROUPS[self]=owner,group,gradient,_tensor_binding(gradient),self.step.activity_digest(gradient)
        try:self.step.controller.basic_groups.stage_group(owner,"weights",group,gradient)
        finally:_TIMING_GROUPS.pop(self,None)
        self.rows.add(owner.owner_id)
    def before_for(self,tx):
        if not any(candidate is tx for candidate,_token in self.step._proposals):
            raise RuntimeError("router child is not retained by this exact actual step")
        return self.before_states[tx._owner]
    def publish(self):
        self.require()
        from .basic_group_update import prepare_basic_learning_group_update
        self.phase="planning";self.step.phase="planning"
        with torch.no_grad():
            for name in sorted(self.rows):
                source=BasicRouterProposalSource(_KEY,self,self.step.owners[name])
                if source.group_count:prepare_basic_learning_group_update(source.owner,source)
            self.phase="applying";self.step.phase="applying"
            for index,(tx,_token)in enumerate(self.step._proposals):
                token=self.snapshot.authorize_proposal(self.step,tx);self.step._proposals[index]=tx,token
            for tx,token in self.step._proposals:tx.apply();token.record_local_pair()
            for tx,_token in reversed(self.step._proposals):tx.close()
            self.snapshot.install_rng_after(self.step,self.step.trial_rng_state())
            pairs=tuple((name,owner._canonical_state)for name,owner in self.step.owners.items())
            from .basic_batch_snapshot import _rng_sha
            head=self.before_head[0]+1,pairs,_rng_sha(self.snapshot._rng_after,self.batch.domain)
            self.snapshot.publish_local(self.step,head)
        self.receipt=self.snapshot._publication.router_receipt
        self.phase="published"
        return self.receipt
    def close(self):
        if self.closed:return
        if self.receipt is None:raise BasicOwnerCleanupPending(self,RuntimeError("router tick lacks known complete local publication"))
        self.receipt.require(self.snapshot)
        if any(not tx._closed for tx,_token in self.step._proposals):raise RuntimeError("router child cleanup remains unresolved")
        publication=self.receipt.publication
        if self not in _PREFIX_RETIRED:
            publication.close_router_prefix(self.receipt)
            _PREFIX_RETIRED[self]=publication
        elif _PREFIX_RETIRED[self]is not publication:
            raise RuntimeError("router prefix cleanup belongs to another actual publication")
        for name in self.rows:
            self.step.controller.database.execute("DELETE FROM basic_derivatives WHERE owner=?",(name,))
        self.step.controller.database.commit()
        if self.snapshot._publication is not publication:
            raise RuntimeError("router journal cleanup lost its original retained publication")
        self.snapshot._publication=None
        self.step._proposals.clear();self.snapshot._proposals.clear()
        self.step.phase,self.snapshot.phase="collecting","learning"
        self.route.completed_ticks=self.ordinal
        self.batch.pending=None;self.closed=True;_CUSTODY.discard(self)


class BasicRouterProposalSource:
    """Existing bounded journal -> same exponential plain-trit update rule."""
    def __init__(self,key,tick,owner):
        if key is not _KEY:raise TypeError("router proposal is actual timing-source private")
        tick.require(planning=True)
        self.tick,self.step,self.owner,self._seen=tick,tick.step,owner,set()
        self.group_count=self.step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives WHERE owner=?",(owner.owner_id,)).fetchone()[0]
        _SOURCES.add(self)
    def descriptors(self):
        require_router_proposal(self,self.owner)
        from .basic_group_update import BasicGroupReplacement
        for stream,group,_count in self.step.controller.basic_groups.group_specs(self.owner):
            if stream!="weights":raise RuntimeError("plain recurrent blocks have no bias/contact state")
            yield BasicGroupReplacement(stream,group,None)
    def replacement(self,stream,group,spec,span,covering):
        require_router_proposal(self,self.owner)
        if stream!="weights"or group in self._seen:raise RuntimeError("router stochastic group cannot be planned twice")
        self._seen.add(group)
        gradient=self.step.controller.basic_groups.group_gradient(self.owner,stream,group,span.trits)
        from .basic_ternary_codec import _group_rank
        import struct
        rank,old=_group_rank(covering,span),[]
        for _index in range(span.trits):rank,digit=divmod(rank,3);old.append(digit-1)
        scale=struct.unpack("<e",self.owner._read_bytes(self.owner._basic_scales_le,group*2,2))[0]
        # Local STDP is additive physical timing, distinct from the ordinary
        # Basic loss-gradient exponential rule. Saturation is a unit trit step.
        probability=(gradient.abs()*(self.route_rate/scale)).clamp_max(1.)
        from .training_randomness import learning_rand
        self.step._planning_source=self
        try:draws=learning_rand((span.trits,),dtype=torch.float32,device="cpu")
        finally:self.step._planning_source=None
        direction=-gradient.sign().to(torch.int8)
        return tuple(max(-1,min(1,value+int(direction[i])*int(draws[i]<probability[i])))for i,value in enumerate(old))
    @property
    def route_rate(self):return self.tick.route.declaration.learning_rate


class BasicRouterBlockBirth:
    """Actual canonical zero Source; no RNG draws/default-none shortcut."""
    def __init__(self,key,append):
        if key is not _KEY:raise TypeError("plain block birth is Root-private")
        from .basic_native_factory import BasicMatrixDeclaration
        self.append=append;self.domain=append.tick.batch.domain
        recipe=append.recipe
        self.declaration=BasicMatrixDeclaration(recipe.qualified_name,recipe.layout,recipe.shared_scale)
        self.owner,self.complete,self.before_rng=None,False,self.domain._rng_state()
        _BLOCK_BIRTHS.add(self)
    def bind(self,owner):
        append=self.append;tick=append.tick
        from .native_core_paging import current_native_core_pager
        if(append not in _APPENDS or append.source is not self or _CURRENT.get()is not tick
                or tick.batch.pending is not tick or not tick.step._admitting
                or current_native_core_pager()is not tick.snapshot.pager
                or owner._policy is not tick.snapshot.policy or owner._pager is not tick.snapshot.pager
                or owner.layout is not self.declaration.layout or owner.owner_id!=self.declaration.qualified_name):
            raise RuntimeError("zero block Source lost its actual Root constructor/admission")
        if self.owner is None:
            self.owner=owner;append.owner=owner;self.domain._children.append(owner)
        elif self.owner is not owner:raise RuntimeError("Root zero Source cannot initialize another owner")
        tick.batch.require(verify_bytes=True);tick.check_timing_inputs()
        return self
    def require(self,owner):return self.bind(owner)
    def fill(self,owner):
        self.require(owner)
        from .basic_ternary_codec import iter_pack_trits,iter_pack_shared_scale
        import struct
        result=[];spec=owner.layout.weights
        for name,chunks in(("_basic_codes",iter_pack_trits(repeat(0,spec.count),spec.count,chunk_bytes=65536)),
                ("_basic_scales_le",iter_pack_shared_scale(1.,spec.groups,chunk_bytes=65536))):
            target=owner._buffers[name];digest=hashlib.sha256();offset=0
            for chunk in chunks:
                self.require(owner);digest.update(chunk);owner._require_window()
                owner._window[:len(chunk)]=chunk
                with torch.no_grad():target[offset:offset+len(chunk)].copy_(owner._window_tensor[:len(chunk)])
                offset+=len(chunk)
            if offset!=target.numel()or owner._digest(target)!=digest.digest():
                raise BasicSourceIntegrityError("Root-born block differs from actual original zero/F16 stream")
            result.append((name,digest.digest()))
        return tuple(result)
    def finish(self,owner):self.require(owner);self.complete=True


class BasicRouterAppend:
    def __init__(self,key,tick,topology,name):
        if key is not _KEY:raise TypeError("Root append cannot be caller-issued")
        self.tick,self.topology,self.key=tick,topology,name
        self.recipe=router_block_recipe(topology.declaration,name)
        self.owner,self.source,self.registered=None,None,False
        self.aborted=False
        self.retirement_actor=None
        _APPENDS.add(self);self.source=BasicRouterBlockBirth(_KEY,self)
        _APPEND_ORIGINS[self]=tick,topology,name,self.recipe,self.source
    def admit(self):
        self.tick.require();source=self.tick.snapshot;domain=source.domain;step=self.tick.step
        from .basic_packed_owner import BasicPackedOwner
        if self.owner is not None:raise BasicOwnerCleanupPending(self,RuntimeError("Root append retains its original partial constructor"))
        from .basic_learning import reserve_basic_owner_append
        reserve_basic_owner_append(step, self.source)
        step._admitting=True
        try:
            with source.pager.construction(from_checkpoint=False):
                owner=BasicPackedOwner(self.recipe.layout,policy=source.policy,owner_id=self.recipe.qualified_name,
                    kernel_directory=domain.kernel_directory,birth_source=self.source)
            _RETURNED[self.source]=owner # Only AFTER genuine __init__ return.
        finally:step._admitting=False
        if self.owner is not owner or not self.source.complete:raise BasicSourceIntegrityError("Root append lost actual complete zero owner")
        self.topology.append(self)
        domain._owners[owner.owner_id]=owner;domain._nodes[owner.owner_id]=owner
        source.pager.bind_names((("",domain._root),))
        with source.pager._lock,owner._claim_lock:
            source._states[owner]=owner._canonical_state;source._expected_states[owner]=owner._canonical_state
            source._metadata[owner]=owner._metadata()[:-2]
            source._expected_bindings[owner]=tuple((key,_tensor_binding(value))for key,value in owner._canonical())
            source._pins[owner]=source.pager.pin_cpu_source(owner,expected_name=owner.owner_id,expected_policy=source.policy)
            source._claims.append(owner);owner._basic_learning_step=step;owner._phase="basic-learning"
        step.owners[owner.owner_id]=owner
        step.controller.owners[owner.owner_id]=owner;step.controller.names[id(owner)]=owner.owner_id
        from .basic_native_factory import _OWNER_DOMAINS
        _OWNER_DOMAINS[owner]=domain
        self.tick.before_states[owner]=owner._canonical_state
        self.tick.batch.record_append(self);self.registered=True
        return owner
