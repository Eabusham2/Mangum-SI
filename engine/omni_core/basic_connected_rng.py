"""One privately bound learning-RNG bank for an actual connected Basic Root.

Retained generators are initialized ONLY from original admitted U8 source
states. Their namespace hashes are never seeds. The bank's packed current
state is a single existing-Snapshot beforeimage; publication/OLD cannot give
different regions independent fates or independent derivative controllers.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import inspect
import threading
import weakref
from types import MappingProxyType
from typing import NamedTuple

import torch

from .basic_packed_owner import BasicSourceIntegrityError

_KEY=object()
_BANKS,_ORIGINS,_TRIALS,_REGIONS=(weakref.WeakKeyDictionary()for _ in range(4))
_TRIAL_ORIGINS=weakref.WeakKeyDictionary()
_INITIAL=weakref.WeakKeyDictionary()
_INITIAL_WRAPPERS=weakref.WeakKeyDictionary()
_NAMESPACE_BANKS,_NAMESPACE_ORIGINS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_NAMESPACE_RESTORED=weakref.WeakSet()
_REGION=ContextVar("omni_actual_basic_connected_regional_rng",default=None)
_CUSTODY=set()
_INSTALLS,_INSTALLING=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()


class _InstallOrigin(NamedTuple):
    bank:object
    source:object
    token:object
    before:object
    before_binding:tuple
    before_sha:bytes
    after:object
    after_binding:tuple
    after_sha:bytes
    after_token:object
    generators:tuple
    parts:tuple
    positions:tuple
    initial:tuple
    kind:str


class _InstallProgress:
    """Only private storage custody; no writable actor field authorizes it."""
    def __init__(self,initial):self.position,self.complete=initial,False


def _raw(value):
    if type(value)is not torch.Tensor or value.device.type!="cpu"or value.dtype!=torch.uint8 or value.ndim!=1 or not value.is_contiguous():
        raise TypeError("Basic connected learning RNG is exact contiguous CPU U8 activity")
    return value.numpy().tobytes()


def _source(value,domain=None):
    # Exact source union is owned by the connected factory, not a DATA flag.
    from .basic_connected_factory import require_basic_connected_source
    return require_basic_connected_source(value,domain)


def _install_actor(actor):
    """Closed original local-publication/Root-OLD union, not a caller flag."""
    from .basic_batch_snapshot import _Publication,_PUBLICATIONS,_Restoration,_RESTORES,require_basic_batch_snapshot
    if type(actor)is _Publication and actor in _PUBLICATIONS:
        source=actor.source
        if(source._publication is not actor or actor.closed or actor.phase!="prepared"
                or source._restoration is not None or source._step is not actor.step
                or actor.token is not source.source_token or actor.step.source_token is not actor.token):
            raise BasicSourceIntegrityError("Basic regional RNG lost its actual original publication actor")
        actor.require();kind="publication"
    elif type(actor)is _Restoration and actor in _RESTORES:
        source=actor.source
        if(source._restoration is not actor or source.phase!="restoring"or source._fate is not None
                or source._closed or not actor.rng_transition):
            raise BasicSourceIntegrityError("Basic regional RNG lost its actual original Root OLD actor")
        kind="restoration"
    else:raise TypeError("Basic regional RNG installation needs its actual publication/Root OLD issuer")
    require_basic_batch_snapshot(source,source.domain);source._require_host();source._identity()
    bank=basic_connected_rng_bank(source.domain)
    if bank is None:raise TypeError("Basic regional RNG actor has no actual original bank")
    return bank,source,kind


def _install_origin(actor,*,current=True):
    bank,source,kind=_install_actor(actor)
    saved=_INSTALLS.get(actor)
    if saved is None:return bank,source,kind,None,None
    origin,progress=saved
    from .basic_packed_owner import _tensor_binding
    if(origin.bank is not bank or origin.source is not source or origin.token is not source.source_token
            or origin.kind!=kind or tuple(bank.generators.items())!=origin.generators
            or _tensor_binding(origin.before)!=origin.before_binding or hashlib.sha256(_raw(origin.before)).digest()!=origin.before_sha
            or _tensor_binding(origin.after)!=origin.after_binding or hashlib.sha256(_raw(origin.after)).digest()!=origin.after_sha
            or current and source.domain._expected_rng is not origin.before and source.domain._expected_rng is not origin.after_token):
        raise BasicSourceIntegrityError("Basic regional RNG changed its privately sealed original/candidate pair")
    if(kind=="publication"and(actor.before_token is not origin.before or actor.after is not origin.after
            or actor.before_sha!=origin.before_sha.hex()or actor.after_sha!=origin.after_sha.hex())):
        raise BasicSourceIntegrityError("Basic original RNG publication replaced its issued pair")
    if kind=="restoration"and(source.rng_before is not origin.after or source._before_expected_rng is not origin.after_token):
        raise BasicSourceIntegrityError("Basic Root OLD changed its actual original RNG image/token")
    return bank,source,kind,origin,progress


class BasicConnectedRngBank:
    def __init__(self,key,domain,source,states,owner_streams):
        if key is not _KEY:raise TypeError("Basic connected RNG banks have no caller/JSON issuer")
        _source(source,domain)
        from .basic_native_factory import require_basic_domain,_GENERATORS
        require_basic_domain(domain)
        if domain in _BANKS or domain._generator is not _GENERATORS.get(domain)or domain._rng_ready:
            raise RuntimeError("Basic connected bank must join the actual still-deferred original domain")
        expected=("root",*(item["streamId"]for item in source.descriptor["rngBank"]["regions"]))
        if(type(states)is not tuple or tuple(name for name,_state in states)!=expected
                or type(owner_streams)is not tuple or tuple(owner_streams)!=tuple((item["name"],item["rngStream"])for item in source.owner_layouts())):
            raise TypeError("Basic connected RNG membership differs from its actual immutable source plan")
        self.domain,self.policy,self.pager,self.thread=domain,domain.policy,domain.pager,threading.get_ident()
        self.source,self.closed=source,False
        self.generators={};self.extents=[];self.owner_streams=MappingProxyType(dict(owner_streams))
        self._regions=weakref.WeakKeyDictionary()
        _BANKS[domain]=self;_CUSTODY.add(self)
        _INITIAL[self]=(domain,source,self.policy,self.pager,self.thread,self.generators,self.extents,self.owner_streams,self._regions)
        domain._connected_rng_bank=self  # BEFORE any original CPU set_state effect.
        # Private origin is installed before any set_state/native call. No
        # reserve callback occurs here: original domain/source custody owns
        # the complete bounded bank reservation before this actual birth.
        for index,(name,state)in enumerate(states):
            raw=_raw(state)
            if not 1<=len(raw)<=65536:raise ValueError("Basic original CPU RNG state has another admitted extent")
            generator=domain._generator if index==0 else torch.Generator(device="cpu")
            self.generators[name]=generator;self.extents.append(len(raw))
            generator.set_state(state)
        wrapped=MappingProxyType(self.generators),tuple(self.extents)
        _INITIAL_WRAPPERS[self]=wrapped  # Actual wrapper objects BEFORE either public store.
        self.generators,self.extents=wrapped
        _ORIGINS[self]=(domain,self.policy,self.pager,self.thread,source,self.generators,
            tuple(self.generators.items()),self.extents,self.owner_streams,tuple(owner_streams),self._regions)
        self.require()

    def require(self):
        original=_ORIGINS.get(self)
        if(original is None or self.closed or _BANKS.get(self.domain)is not self
                or self.thread!=threading.get_ident()or self.domain._connected_rng_bank is not self
                or(self.domain,self.policy,self.pager,self.thread,self.source,self.generators)!=original[:6]
                or tuple(self.generators.items())!=original[6]or self.extents is not original[7]
                or self.owner_streams is not original[8]or tuple(self.owner_streams.items())!=original[9]or self._regions is not original[10]
                or self.domain.policy is not self.policy or self.domain.pager is not self.pager):
            raise BasicSourceIntegrityError("Basic connected learning bank lost its original same-Root identity")
        from .basic_native_factory import _GENERATORS
        if self.generators["root"]is not _GENERATORS.get(self.domain)or self.domain._generator is not self.generators["root"]:
            raise BasicSourceIntegrityError("Basic connected bank replaced its actual original Root generator")
        if any(type(value)is not torch.Generator or value.device.type!="cpu"for value in self.generators.values()):
            raise BasicSourceIntegrityError("Basic connected bank substituted an original CPU stream")
        return self

    def state(self):
        self.require()
        values=tuple(value.get_state()for value in self.generators.values())
        if tuple(value.numel()for value in values)!=self.extents:raise BasicSourceIntegrityError("Basic connected CPU state extent changed")
        return torch.cat(values)

    def root_state(self):
        self.require();return self.generators["root"].get_state()

    def _parts(self,state):
        self.require();_raw(state)
        if state.numel()!=sum(self.extents):raise ValueError("Basic connected packed beforeimage omitted an original RNG stream")
        result=[];offset=0
        for amount in self.extents:
            result.append(state.narrow(0,offset,amount));offset+=amount
        return tuple(result)

    def install(self,state,*,actor):
        """The SAME issued candidate, with per-stream pre-write custody."""
        from .basic_native_factory import BasicNativeDomain
        frame=inspect.currentframe()
        try:
            caller=None if frame is None else frame.f_back
            if(caller is None or caller.f_code is not BasicNativeDomain._install_rng_state.__code__
                    or caller.f_locals.get("self")is not self.domain or caller.f_locals.get("value")is not state
                    or caller.f_locals.get("actor")is not actor):
                raise TypeError("Basic bank writes belong only to the actual common RNG setter")
        finally:del frame
        bank,source,kind,origin,progress=_install_origin(actor)
        if bank is not self:raise TypeError("Basic RNG installation cannot borrow another original bank")
        if origin is None:
            if _INSTALLING.get(self)is not None:raise RuntimeError("Basic bank retains another original partial installation")
            before=self.domain._expected_rng
            target=actor.after if kind=="publication"else source.rng_before
            after_token=target if kind=="publication"else source._before_expected_rng
            if state is not target:raise TypeError("Basic bank cannot select another caller-provided RNG image")
            if kind=="publication"and before is not actor.before_token:
                raise BasicSourceIntegrityError("Basic RNG publication lost its actual predecessor token")
            if kind=="restoration"and before is not source._before_expected_rng and before is not source._rng_after:
                raise BasicSourceIntegrityError("Basic RNG OLD has another actual current frontier")
            from .basic_packed_owner import _tensor_binding
            before_parts,after_parts=self._parts(before),self._parts(state)
            parts=[];offset=0
            for first,last in zip(before_parts,after_parts):
                parts.append((offset,first.numel(),hashlib.sha256(_raw(first)).digest(),hashlib.sha256(_raw(last)).digest()))
                offset+=first.numel()
            parts=tuple(parts)
            initial=(0,False)
            positions=tuple(((index,True),(index+1,False))for index in range(len(parts)))
            origin=_InstallOrigin(self,source,source.source_token,before,_tensor_binding(before),hashlib.sha256(_raw(before)).digest(),
                state,_tensor_binding(state),hashlib.sha256(_raw(state)).digest(),after_token,
                tuple(self.generators.items()),parts,positions,initial,kind)
            progress=_InstallProgress(initial)
            # One private record, including EVERY possible attempted/ACK
            # position, exists before the FIRST generator mutation. These
            # small descriptors reuse this actual Snapshot's control grant.
            _INSTALLS[actor]=origin,progress
        elif state is not origin.after:raise BasicSourceIntegrityError("Basic retained bank install changed its actual candidate")
        self._resume_install(actor)

    def _read_install_prefix(self,origin,progress):
        position=progress.position
        if position is not origin.initial and not any(position is value for pair in origin.positions for value in pair):
            raise BasicSourceIntegrityError("Basic private RNG install cursor has no actual issued position")
        cursor,attempting=position
        acknowledged=position
        for index,((_name,generator),(_offset,_count,before_sha,after_sha))in enumerate(zip(origin.generators,origin.parts)):
            actual=hashlib.sha256(_raw(generator.get_state())).digest()
            if index<cursor:
                if actual!=after_sha:raise BasicSourceIntegrityError("Basic completed regional RNG prefix changed")
            elif index==cursor and attempting:
                if actual==after_sha:acknowledged=origin.positions[index][1]
                elif actual!=before_sha:raise BasicSourceIntegrityError("Basic attempted regional RNG has neither original nor candidate bytes")
            elif actual!=before_sha:raise BasicSourceIntegrityError("Basic untouched regional RNG suffix changed")
        progress.position=acknowledged  # Only actual whole-prefix readback may ACK this one attempted call.

    def _resume_install(self,actor):
        bank,_source_,_kind,origin,progress=_install_origin(actor)
        if bank is not self or origin is None:raise TypeError("Basic bank resume has no original private installation")
        pending=_INSTALLING.get(self)
        if pending is not None and pending is not actor:raise RuntimeError("Basic original bank still owns another install actor")
        if pending is None:
            if progress.position is not origin.initial and not progress.complete:
                raise BasicSourceIntegrityError("Basic partially written bank lost its original pending custody")
            if not progress.complete:_INSTALLING[self]=actor
        self._read_install_prefix(origin,progress)
        for index in range(progress.position[0],len(origin.parts)):
            generator=origin.generators[index][1]
            target=origin.after.narrow(0,origin.parts[index][0],origin.parts[index][1])
            progress.position=origin.positions[index][0]  # BEFORE the actual set_state may lose RETURN.
            generator.set_state(target)
            if hashlib.sha256(_raw(generator.get_state())).digest()!=origin.parts[index][3]:
                raise BasicSourceIntegrityError("Basic regional RNG candidate failed original stream readback")
            progress.position=origin.positions[index][1]
        self._read_install_prefix(origin,progress)
        progress.complete=True
        if _INSTALLING.get(self)is actor:_INSTALLING.pop(self)

    def prepare_trial(self,step):
        self.require()
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step)
        if step.domain is not self.domain or step in _TRIALS or step.phase!="preparing":
            raise RuntimeError("Basic connected trial streams need the actual once-only same-Step preparation")
        values={}
        for name,state in zip(self.generators,self._parts(step.snapshot.rng_before)):
            generator=torch.Generator(device="cpu");values[name]=generator;generator.set_state(state)
        values=MappingProxyType(values)
        _TRIALS[step]=values
        _TRIAL_ORIGINS[step]=(self,values,tuple(values.items()),step.snapshot,step.source_token,step._thread)
        return values["root"]

    def _trial(self,step):
        self.require();original=_TRIAL_ORIGINS.get(step);values=_TRIALS.get(step)
        if(original is None or original[0]is not self or values is not original[1]or tuple(values.items())!=original[2]
                or step.domain is not self.domain or step.snapshot is not original[3]or step.source_token is not original[4]
                or step._thread!=original[5]or step._thread!=threading.get_ident()or step._closed):
            raise BasicSourceIntegrityError("Basic connected trial bank replaced the actual Step/S0 membership")
        return values

    def trial_generator(self,step,owner=None):
        values=self._trial(step)
        if owner is None:
            planned=step._planning_source
            if planned is not None:owner=planned.owner
        if owner is not None:
            from .basic_native_factory import _OWNER_DOMAINS
            if _OWNER_DOMAINS.get(owner)is not self.domain or step.owners.get(owner.owner_id)is not owner:
                raise TypeError("Basic regional random draw has no actual same-Step canonical owner")
            name=self.owner_streams.get(owner.owner_id)
            if name is None:
                from .basic_connected_factory import basic_connected_appended_owner_stream
                name=basic_connected_appended_owner_stream(self.domain,owner)
        else:
            from .basic_substrate import current_basic_substrate_batch
            memory=current_basic_substrate_batch(step)
            if memory is not None:
                from .basic_connected_memory import basic_connected_memory_stream
                name=basic_connected_memory_stream(self.domain,memory.memory)
            else:name=None
            region=_REGION.get();receipt=None if region is None else _REGIONS.get(region)
            if name is None and receipt is None:name="root"
            elif name is None:
                if receipt[0]()is not self or self._regions.get(region)!=receipt:
                    raise BasicSourceIntegrityError("Basic regional activity lost its private source bank binding")
                name=receipt[1]
        if name not in values:raise BasicSourceIntegrityError("Basic owner/activity has no retained original RNG stream")
        return values[name]

    def trial_state(self,step):
        values=self._trial(step)
        result=tuple(value.get_state()for value in values.values())
        if tuple(value.numel()for value in result)!=self.extents:raise BasicSourceIntegrityError("Basic complete trial RNG extent changed")
        return torch.cat(result)

    def install_trial(self,step,state):
        values=self._trial(step);parts=self._parts(state)
        for generator,value in zip(values.values(),parts):generator.set_state(value)
        if not torch.equal(self.trial_state(step),state):raise BasicSourceIntegrityError("Basic complete trial bank restore failed actual readback")

    def record(self):
        self.require();result=[]
        for name,value in self.generators.items():
            state=value.get_state();raw=_raw(state)
            result.append({"streamId":name,"key":"state.basic_private_rng"if name=="root"else"state.basic_connected_rng."+name,
                "bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()})
        return {"format":"omni-basic-connected-rng-bank-state","version":1,"streams":result}


def basic_connected_rng_bank(domain):
    value=_BANKS.get(domain)
    return None if value is None else value.require()


def reconcile_basic_connected_rng_install(actor):
    """Only finish an ALREADY-issued original stream prefix, never issue one."""
    bank,_source_,_kind,origin,_progress=_install_origin(actor)
    if origin is None:
        if _INSTALLING.get(bank)is not None:raise RuntimeError("Basic bank retains another actual RNG install")
        return False
    bank._resume_install(actor)
    return True


def retire_basic_connected_rng_install(actor):
    """Metadata-only retirement at the existing prefix/fate/OLD boundary."""
    from .basic_batch_snapshot import _Publication,BasicBatchSnapshot
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        if type(actor)is _Publication:
            allowed=(_Publication.close_router_prefix,_Publication.close_memory_prefix,_Publication.close_growth_prefix,
                _Publication.close_operation_prefix,_Publication.close)
            valid=caller is not None and any(caller.f_code is method.__code__ for method in allowed)and caller.f_locals.get("self")is actor
        else:
            valid=(caller is not None and caller.f_code is BasicBatchSnapshot.restore.__code__
                and caller.f_locals.get("self")is actor.source and actor.source._restoration is actor)
        if not valid:raise TypeError("Basic RNG install metadata retires only at its actual original common boundary")
    finally:del frame
    if _INSTALLS.get(actor)is None:return  # A failed original clone never issued a bank write.
    bank,_source_,_kind,origin,progress=_install_origin(actor,current=False)
    if not progress.complete or _INSTALLING.get(bank)is not None:
        raise RuntimeError("Basic bank still retains its original partial RNG installation")
    _INSTALLS.pop(actor,None)


def require_basic_connected_rng_quiescence(domain):
    bank=basic_connected_rng_bank(domain)
    if bank is not None and _INSTALLING.get(bank)is not None:
        raise RuntimeError("Basic pending regional RNG prefix is not an executable/saveable source")


def prepare_basic_connected_rng(domain,source,states):
    _source(source,domain)
    return BasicConnectedRngBank(_KEY,domain,source,states,
        tuple((item["name"],item["rngStream"])for item in source.owner_layouts()))


def bind_basic_connected_region_rng(source,region,stream):
    """Only the authentic in-flight constructor may associate a real region."""
    _source(source)
    from .basic_connected_factory import require_basic_connected_region
    domain=require_basic_connected_region(source,region,constructing=True)
    bank=basic_connected_rng_bank(domain)
    from .basic_connected_factory import _REGIONS as actual_regions
    node=actual_regions[region][1]
    expected=None if bank is None else bank.owner_streams.get(node.prefix+"memory_bridge")
    if bank is None or stream!=expected or stream not in bank.generators or region in _REGIONS:
        raise TypeError("Basic connected region cannot substitute/reissue a learning stream")
    receipt=weakref.ref(bank),stream
    _REGIONS[region]=receipt;bank._regions[region]=receipt


@contextmanager
def basic_connected_region_random(region):
    receipt=_REGIONS.get(region)
    if receipt is None:
        yield
        return
    bank=receipt[0]()
    if bank is None:raise BasicSourceIntegrityError("Basic retained region outlived its actual Root RNG custody")
    bank.require()
    token=_REGION.set(region)
    try:yield
    finally:_REGION.reset(token)


def retire_basic_connected_trial(step):
    original=_TRIAL_ORIGINS.get(step)
    if original is None:return
    if not step._closing or step.phase!="closing":
        raise RuntimeError("Basic connected trial RNG cannot retire before the actual Step fate")
    original[0]._trial(step)
    _TRIALS.pop(step,None);_TRIAL_ORIGINS.pop(step,None)


def retire_basic_connected_rng(domain):
    bank=_BANKS.get(domain)
    if bank is None:return
    if domain._phase!="closing"or not domain._busy or domain._learning_step is not None or domain._batch_snapshot is not None:
        raise RuntimeError("Basic regional RNG custody retires only after the actual common Root owners/Step")
    if bank in _ORIGINS:bank.require()
    else:_require_partial_bank(bank,domain)
    if any(value[0]is bank for value in _TRIAL_ORIGINS.values()):raise RuntimeError("Basic connected bank still owns actual trial streams")
    if _INSTALLING.get(bank)is not None or any(value[0].bank is bank for value in _INSTALLS.values()):
        raise RuntimeError("Basic bank still owns an actual publication/OLD RNG transition")
    for region in tuple(bank._regions):_REGIONS.pop(region,None)
    bank._regions.clear();bank.closed=True
    _BANKS.pop(domain,None);_ORIGINS.pop(bank,None);_INITIAL.pop(bank,None);_INITIAL_WRAPPERS.pop(bank,None);_CUSTODY.discard(bank)
    if domain._connected_rng_bank is bank:domain._connected_rng_bank=None


def _require_partial_bank(bank,domain):
    original=_INITIAL.get(bank);wrappers=_INITIAL_WRAPPERS.get(bank)
    if(original is None or(domain,bank.source,bank.policy,bank.pager,bank.thread)!=original[:5]
            or _BANKS.get(domain)is not bank or domain._connected_rng_bank is not bank
            or bank.generators is not original[5]and(wrappers is None or bank.generators is not wrappers[0])
            or bank.extents is not original[6]and(wrappers is None or bank.extents is not wrappers[1])
            or bank.owner_streams is not original[7]or bank._regions is not original[8]or bank.thread!=threading.get_ident()):
        raise BasicSourceIntegrityError("Basic interrupted bank retirement lost its actual original initialization actor")
    return original


def basic_connected_rng_cleanup_entry(domain):
    region=_REGION.get()
    receipt=None if region is None else _REGIONS.get(region)
    if receipt is not None:
        bank=receipt[0]()
        if bank is not None and bank.domain is domain:
            raise RuntimeError("Basic Root cannot close inside actual regional random/activity scope")


def prepare_basic_connected_namespace_rng(namespace,private):
    """Actual Namespace COW of the complete bank, not a second learning fate."""
    from .basic_training_namespace import require_basic_namespace_preparation
    from .basic_native_factory import _GENERATORS
    require_basic_namespace_preparation(namespace)
    original=basic_connected_rng_bank(namespace.original)
    if original is None:return None
    basic_connected_rng_cleanup_entry(namespace.original)
    if(namespace.private_domain is not private or private._namespace is not namespace or namespace in _NAMESPACE_BANKS
            or private in _BANKS or private._rng_ready or _GENERATORS.get(private)is not private._generator):
        raise TypeError("Basic private bank has no exact actual preparing namespace/root generator")
    parts=original._parts(namespace._rng)
    bank=object.__new__(BasicConnectedRngBank)
    bank.domain,bank.policy,bank.pager,bank.thread=private,private.policy,private.pager,threading.get_ident()
    bank.source,bank.closed=original.source,False
    bank.generators={};bank.extents=list(original.extents)
    bank.owner_streams=original.owner_streams;bank._regions=weakref.WeakKeyDictionary()
    _BANKS[private]=bank;_CUSTODY.add(bank)
    _INITIAL[bank]=(private,bank.source,bank.policy,bank.pager,bank.thread,bank.generators,bank.extents,bank.owner_streams,bank._regions)
    _NAMESPACE_BANKS[namespace]=original,bank
    private._connected_rng_bank=bank  # Retain the actual partial initializer before set_state.
    _NAMESPACE_ORIGINS[namespace]=(namespace.original,private,original,bank,namespace._rng,namespace.policy,namespace.thread,())
    for index,(name,state)in enumerate(zip(original.generators,parts)):
        generator=private._generator if index==0 else torch.Generator(device="cpu")
        bank.generators[name]=generator;generator.set_state(state)
    wrapped=MappingProxyType(bank.generators),tuple(bank.extents);_INITIAL_WRAPPERS[bank]=wrapped
    bank.generators,bank.extents=wrapped
    _ORIGINS[bank]=(private,bank.policy,bank.pager,bank.thread,bank.source,bank.generators,
        tuple(bank.generators.items()),bank.extents,bank.owner_streams,tuple(bank.owner_streams.items()),bank._regions)
    regions=[]
    for region,previous in tuple(original._regions.items()):
        if _REGIONS.get(region)is not previous:raise BasicSourceIntegrityError("Basic private bank found a foreign original regional stream binding")
        current=weakref.ref(bank),previous[1]
        regions.append((weakref.ref(region),previous,current));bank._regions[region]=current
    before=_NAMESPACE_ORIGINS[namespace]
    _NAMESPACE_ORIGINS[namespace]=before[:-1]+(tuple(regions),)  # Full immutable return frontier BEFORE publication.
    for reference,_previous,current in regions:_REGIONS[reference()]=current
    bank.require()
    if not torch.equal(bank.state(),namespace._rng):raise BasicSourceIntegrityError("Basic private bank copy differs from the original complete namespace S0")
    return bank


def restore_basic_connected_namespace_rng(namespace):
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace)
    original=_NAMESPACE_ORIGINS.get(namespace)
    if original is None:return
    source,private,before,bank,rng,policy,thread,regions=original
    if(namespace.original is not source or namespace.private_domain is not private or namespace._rng is not rng
            or namespace.policy is not policy or thread!=threading.get_ident()or _NAMESPACE_BANKS.get(namespace)!=(before,bank)):
        raise BasicSourceIntegrityError("Basic private RNG retirement lost its actual original bank/source tuple")
    basic_connected_rng_cleanup_entry(private)
    for reference,previous,current in regions:
        region=reference()
        if region is None:raise BasicSourceIntegrityError("Basic private bank outlived an actual retained region")
        value=_REGIONS.get(region)
        if value is not previous and value is not current:raise BasicSourceIntegrityError("Basic private bank refuses a foreign regional stream restoration")
        _REGIONS[region]=previous
    if not torch.equal(before.state(),rng):raise BasicSourceIntegrityError("Basic namespace changed the original complete learning-RNG bank")
    _NAMESPACE_RESTORED.add(namespace)


def retire_basic_connected_namespace_rng(namespace):
    from .basic_training_namespace import require_basic_namespace_retirement
    require_basic_namespace_retirement(namespace,restored=True)
    original=_NAMESPACE_ORIGINS.get(namespace)
    if original is None:return
    restore_basic_connected_namespace_rng(namespace)
    if namespace not in _NAMESPACE_RESTORED:raise RuntimeError("Basic private bank still owns unpublished regional associations")
    bank=original[3];private=original[1]
    if any(value[0]is bank for value in _TRIAL_ORIGINS.values()):raise RuntimeError("Basic private bank still owns an actual learning Step")
    if bank in _ORIGINS:bank.require()
    else:_require_partial_bank(bank,private)
    bank._regions.clear();bank.closed=True
    _BANKS.pop(private,None);_ORIGINS.pop(bank,None);_INITIAL.pop(bank,None);_INITIAL_WRAPPERS.pop(bank,None);_CUSTODY.discard(bank)
    if private._connected_rng_bank is bank:private._connected_rng_bank=None
    _NAMESPACE_ORIGINS.pop(namespace,None);_NAMESPACE_BANKS.pop(namespace,None);_NAMESPACE_RESTORED.discard(namespace)
