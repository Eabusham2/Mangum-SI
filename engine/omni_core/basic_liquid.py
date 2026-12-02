"""Actual plain Basic CfC cell and pre-admitted activity/autograd envelope.

The three projections are the SAME Basic owners/Step journal; ordinary Torch
nonlinearities operate on activity only. No learned floating master, recurrent
model substitute, global RNG commit or additional persistence store exists.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .basic_activity import activity_binding, logical_digest
from .basic_liquid_layout import BasicCfCDeclaration, CFC_ROLES, cfc_owner_declarations
from .basic_packed_owner import BasicPackedOwner, _BasicOutputStorage, _Fence, _safe_bytes, BasicOwnerCleanupPending, BasicSourceIntegrityError
from . import basic_tables as T


_KEY=object()
_VIEWS,_FRAMES=weakref.WeakKeyDictionary(),weakref.WeakSet()
_COMPLETED=weakref.WeakSet()
_ACTIVE=ContextVar("omni_actual_basic_cfc_activity",default=None)
_CHILD=ContextVar("omni_actual_basic_cfc_projection",default=None)
_ENDING=ContextVar("omni_actual_basic_cfc_producer_retirement",default=None)
_ORIGINALS=weakref.WeakKeyDictionary()
_FAMILIES=weakref.WeakKeyDictionary()
_BACKWARD_FRAMES=weakref.WeakKeyDictionary()
_SOURCE_FENCES=weakref.WeakKeyDictionary()
_SAVED=weakref.WeakKeyDictionary()
_RETURNED={}


def require_basic_cfc(view):
    original=_VIEWS.get(view)
    if type(view) is not BasicCfCCell or original is None:raise TypeError("Basic CfC needs its actual private factory issuer")
    declaration,children,modules,buffers,parameters,policy=original
    if (view._modules is not modules or tuple(modules)!=CFC_ROLES or tuple(modules.values())!=children
            or view._buffers is not buffers or buffers or view._parameters is not parameters or parameters or view.training
            or view._non_persistent_buffers_set or any(getattr(view,k,{}) for k in("_forward_hooks","_forward_pre_hooks","_backward_hooks","_backward_pre_hooks"))):
        raise BasicSourceIntegrityError("Basic CfC original composite/projection structure changed")
    for owner,(name,layout,_scale) in zip(children,cfc_owner_declarations(declaration)):
        if type(owner) is not BasicPackedOwner or owner.owner_id!=name or owner.layout!=layout or owner._policy is not policy:
            raise BasicSourceIntegrityError("Basic CfC lost an actual original plain projection")
    return original


def create_basic_cfc_view(domain,declaration,*children):
    from .basic_native_factory import require_basic_cfc_birth
    require_basic_cfc_birth(domain,declaration,children)
    return BasicCfCCell(_KEY,declaration,children)


def cfc_projection_entry(owner,step=None):
    frame=_ACTIVE.get()
    if frame is None:return
    frame.require()
    if (frame.step is not step or _CHILD.get() is not owner or frame.admitting or owner._active_source is not None):
        raise RuntimeError("Basic CfC callback cannot borrow another projection/learner entry")


def cfc_domain_cleanup_entry(domain):
    frame=_ACTIVE.get()
    if frame is not None and frame.domain is domain:
        raise RuntimeError("Basic domain cannot retire its in-flight CfC activity")


def retain_cfc_projection_binding(step,binding):
    """Enroll only an actual projection's original forward-issued binding."""
    frame=_ACTIVE.get()
    if frame is None:return
    from .basic_autograd import BasicBackwardBinding,require_basic_backward_binding
    if type(binding)is not BasicBackwardBinding:return # The distinct input/state completion gate.
    require_basic_backward_binding(binding)
    frame.require()
    if(frame.step is not step or binding.step is not step or _CHILD.get()is not binding.owner
            or binding.owner not in frame.origin[1]or binding.source is not step.source_token):
        raise RuntimeError("CfC backward enrollment has another actual projection/source")
    _BACKWARD_FRAMES[binding]=frame


def _frame_for_binding(binding):
    frame=_BACKWARD_FRAMES.get(binding)
    if frame is not None:return frame
    from .basic_liquid_learning import BasicCfCBinding,require_cfc_binding
    return require_cfc_binding(binding).frame if type(binding)is BasicCfCBinding else None


@contextmanager
def cfc_backward_scope(binding):
    frame=_frame_for_binding(binding)
    if frame is None:yield;return
    from .basic_learning import current_basic_backward_binding
    if(current_basic_backward_binding()is not binding or binding.step is not frame.step
            or binding.owner not in frame.origin[1]or _ACTIVE.get()is not None):
        raise RuntimeError("CfC backward family scope lacks its actual causal binding/lock")
    active,child=_ACTIVE.set(frame),_CHILD.set(binding.owner)
    try:
        frame.require(bytes=True)
        yield
        frame.require(bytes=True)
    finally:_CHILD.reset(child);_ACTIVE.reset(active)


def cfc_read_boundary(source):
    """Whole fixed family only at real native read/callback boundaries."""
    frame=_ACTIVE.get()
    if frame is None:return
    from .basic_packed_owner import BasicReadSource,_SOURCES
    if(type(source)is not BasicReadSource or source not in _SOURCES
            or source._owner not in frame.origin[1]or _CHILD.get()is not source._owner):
        raise RuntimeError("CfC native boundary has another actual original projection")
    fence=_SOURCE_FENCES.get(source)
    if fence is None or fence[0]is not frame or source._cfc_family_fence is not fence[1]:
        raise RuntimeError("CfC native Source lost its actual original-family fence")
    frame.require(bytes=True)


def prepare_cfc_source_fence(source):
    """Actual child Source owns this mode's LIFO, including lost close ACKs."""
    frame=_ACTIVE.get()
    if frame is None:return
    if source._owner not in frame.origin[1]or _CHILD.get()is not source._owner or source in _SOURCE_FENCES:
        raise RuntimeError("CfC family fence has another actual native child Source")
    frame.require(bytes=True)
    values=tuple(value for owner in frame.origin[1]for _name,value in owner._canonical())
    values+=tuple(value for value in(frame.inputs,frame.state)if value is not None)
    fence=_Fence(values)
    _SOURCE_FENCES[source]=frame,fence;source._cfc_family_fence=fence
    fence.enter()


def close_cfc_source_fence(source):
    original=_SOURCE_FENCES.get(source)
    if original is None:return
    original[1].close() # Cleanup-only: never demand old read bytes/epoch.
    _SOURCE_FENCES.pop(source,None);source._cfc_family_fence=None


def require_cfc_source_retirement(source):
    original=_SOURCE_FENCES.get(source)
    if original is None:return
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    expected=source._extra_fence
    if expected is None or not expected.active:expected=original[1]
    if expected.active and _get_current_dispatch_mode()is not expected.mode:
        raise RuntimeError("CfC actual child must await a nested Source's exact LIFO cleanup")


@contextmanager
def cfc_quota_boundary(step):
    frame=_ACTIVE.get()
    if frame is None:yield;return
    from .basic_learning import current_basic_backward_binding
    binding=current_basic_backward_binding()
    if frame.step is not step or binding is None or _frame_for_binding(binding)is not frame:
        raise RuntimeError("CfC journal callback has another actual derivative source")
    frame.require(bytes=True)
    yield
    frame.require(bytes=True)


class _Envelope(_BasicOutputStorage):
    def __init__(self,key,frame):
        if key is not _KEY or frame not in _FRAMES:raise TypeError("CfC activity promise lacks its actual frame")
        super().__init__(frame.owner)
        self.frame,self.policy=frame,frame.policy
        T._RAM_OWNERS.add(self)
    @property
    def grant_field(self):return "lease"
    def close(self):
        if _ENDING.get() is not self.frame:raise RuntimeError("CfC activity producer retires only at its actual completed/failed frontier")
        super().close()
    def retry_cleanup(self):
        frame=self.frame
        if frame is not None and frame.pending_child is not None:
            frame.pending_child.close();frame.pending_child=None
        pending=T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs:raise RuntimeError("CfC unknown admission requires exact owner cleanup")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active:
            frame=self.frame
            if frame is not None:frame.finish_retirement();self.frame=None


class _RestoredActivity(_BasicOutputStorage):
    """Existing-MSS DATA allocation, never a live CfC forward receipt."""
    def __init__(self,key,owner):
        if key is not _KEY:raise TypeError("CfC restored activity needs its verified existing MSS scope")
        super().__init__(owner)
        self.policy=owner._policy
        T._RAM_OWNERS.add(self)
    @property
    def grant_field(self):return "lease"
    def retry_cleanup(self):
        attempt=T._RAM_PENDING.get(self)
        if attempt is not None:
            if not self.owner._releasing_outputs:raise RuntimeError("CfC restored DATA admission retains its actual owner cleanup")
            attempt.close()
        return super().retry_cleanup()


def cfc_output_pending(value):return type(value) in(_Envelope,_RestoredActivity) and value in T._RAM_PENDING


class _StorageTracker(TorchDispatchMode):
    def __init__(self,frame):super().__init__();self.frame=frame
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        frame=self.frame;frame.require()
        result=func(*args,**(kwargs or {}))
        def walk(value):
            if type(value) is torch.Tensor:
                storage=value.untyped_storage()
                if storage._cdata not in frame.borrowed:frame.promise.bind(value)
            elif type(value) in(tuple,list):
                for child in value:walk(child)
        walk(result)
        return result


class _InputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,joined,state,trigger,frame):
        frame.require();ctx.frame=frame;frame.gate=weakref.ref(ctx)
        return joined,state
    @staticmethod
    def backward(ctx,joined_gradient,state_gradient):
        if torch.is_grad_enabled():raise RuntimeError("Basic CfC higher-order autograd is unqualified")
        frame=ctx.frame
        if frame.gate is None or frame.gate() is not ctx:raise RuntimeError("CfC backward has another actual input gate")
        with frame.guard.activate(frame.owner):
            frame.require(bytes=True)
            for value in(joined_gradient,state_gradient):
                if value is not None:frame.promise.bind(value)
            _COMPLETED.add(frame);frame.guard.backward_complete=True;frame.close_producer()
        return joined_gradient,state_gradient,None,None


class _Frame:
    def __init__(self,key,view,inputs,state,elapsed,step,domain):
        if key is not _KEY:raise TypeError("Basic CfC frame has no public issuer")
        self.view,self.origin=view,require_basic_cfc(view)
        self.owner,self.policy=self.origin[1][0],self.origin[5]
        self.domain,self.step,self.thread=domain,step,threading.get_ident()
        self.inputs,self.state,self.elapsed=inputs,state,elapsed
        self.input_binding=activity_binding(inputs,allow_grad=step is not None)
        self.state_binding=None if state is None else activity_binding(state,allow_grad=step is not None)
        self.input_sha=self.digest(inputs);self.state_sha=None if state is None else self.digest(state)
        self.promise,self.guard,self.gate,self.joined=None,None,None,None
        self.pending_child=None
        self.admitting,self.retired,self.forward_complete=False,False,False
        self.borrowed={v.untyped_storage()._cdata for v in(inputs,state) if v is not None}
        self.borrowed.update(v.untyped_storage()._cdata for owner in self.origin[1] for _name,v in owner._canonical())
        self.borrowed.update(owner._window_tensor.untyped_storage()._cdata for owner in self.origin[1])
        if step is not None:self.borrowed.add(step.autograd_trigger.untyped_storage()._cdata)
        _FRAMES.add(self);view._frames.append(self)
        self.promise=_Envelope(_KEY,self) # Strong actual custody BEFORE quota.
        _ORIGINALS[self]=(view,self.origin,inputs,state,elapsed,step,domain,self.thread,
            self.input_binding,self.state_binding,self.input_sha,self.state_sha,self.promise)
        # Immutable original state/metadata/seal, before the first envelope
        # callback. Read each owner in bounded windows; no combined pin or
        # dense/resident learned-family copy is required.
        _FAMILIES[self]=tuple((owner,owner._canonical_state,owner._metadata(),owner._canonical_digest)
            for owner in self.origin[1])
        try:self.require_family()
        except BaseException as error:
            self.close_producer();self.retire_source_refs()
            error.retirement_owner=self
            raise
    def digest(self,value):
        owner=self.owner;owner._require_window()
        return logical_digest(value,owner._window,owner._window_address)
    def require(self,*,bytes=False):
        original=_ORIGINALS.get(self)
        worker=False
        if self.thread!=threading.get_ident() and self.guard is not None:
            from .basic_learning import current_basic_backward_binding
            binding=current_basic_backward_binding()
            worker=binding is not None and _frame_for_binding(binding)is self
        if (self not in _FRAMES or original is None or self.retired or self.thread!=threading.get_ident() and not worker
                or require_basic_cfc(self.view) is not self.origin or self not in self.view._frames):
            raise RuntimeError("Basic CfC frame lost its original view/thread/lifetime")
        actual=(self.view,self.origin,self.inputs,self.state,self.elapsed,self.step,self.domain,self.thread,
            self.input_binding,self.state_binding,self.input_sha,self.state_sha,self.promise)
        if(any(actual[i] is not original[i] for i in(0,1,2,3,5,6,12))
                or any(actual[i]!=original[i] for i in(4,7,8,9,10,11))):
            raise BasicSourceIntegrityError("Basic CfC original pre-admission activity/domain frontier changed")
        if (self.owner is not self.origin[1][0] or self.policy is not self.origin[5]
                or self.promise.owner is not self.owner or self.promise.policy is not self.policy
                or self.promise not in self.owner._outputs):
            raise BasicSourceIntegrityError("Basic CfC activity lost its actual original owner/lease custody")
        if activity_binding(self.inputs,allow_grad=self.step is not None)!=self.input_binding or (
                self.state is not None and activity_binding(self.state,allow_grad=self.step is not None)!=self.state_binding):
            raise BasicSourceIntegrityError("Basic CfC original input/state geometry changed")
        if bytes and(self.digest(self.inputs)!=self.input_sha or self.state is not None and self.digest(self.state)!=self.state_sha):
            raise BasicSourceIntegrityError("Basic CfC original input/state raw bytes changed")
        if bytes:self.require_family()
    def require_family(self):
        family=_FAMILIES.get(self)
        if family is None:raise RuntimeError("CfC lacks its actual original learned-family frontier")
        for owner,state,metadata,digest in family:
            if(owner._canonical_state is not state or owner._metadata()!=metadata
                    or owner._canonical_digest!=digest or owner._digests()!=digest):
                raise BasicSourceIntegrityError("CfC original three-owner learned family changed")
    @contextmanager
    def admission(self):
        before=None if self.step is None else self.step._admitting
        if self.admitting or before:raise RuntimeError("CfC activity admission cannot reenter")
        self.admitting=True
        if self.step is not None:self.step._admitting=True
        try:yield
        finally:
            self.admitting=False
            if self.step is not None:self.step._admitting=before
    def prepare(self):
        d=self.origin[0];batch=self.inputs.shape[0];joined=batch*(d.input_size+d.hidden_size);hidden=batch*d.hidden_size
        pager=self.domain._working_pager
        chunk=65536 if pager is None else max(1,pager.device_tile_budget_bytes//16)*4
        pager_binding=None
        if pager is not None:
            from .basic_autograd import _pager_frame
            pager_binding=_pager_frame(pager)
        pages=(joined*4+max(1,chunk)-1)//max(1,chunk)
        # Conservative whole-call forward/backward envelope, not large-model
        # fit/allocator isolation. All nonlinear tensors are ACTIVITY only.
        amount=_safe_bytes(262144+32*joined*4+128*hidden*4+pages*8192
            +self.inputs.untyped_storage().nbytes()+(0 if self.state is None else self.state.untyped_storage().nbytes()))
        # No native child or callback-owning backward binding exists yet;
        # this fence is scoped ONLY to the original envelope admission.
        values=tuple(v for v in(self.inputs,self.state)if v is not None)
        values+=tuple(v for owner in self.origin[1]for _name,v in owner._canonical())
        fence=_Fence(values);fence.enter()
        try:
            with self.admission():T._reserve(self.promise,amount,"Basic CfC complete activity/autograd envelope")
        finally:fence.close()
        self.require(bytes=True)
        if pager is not self.domain._working_pager or pager is not None and _pager_frame(pager)!=pager_binding:
            raise BasicSourceIntegrityError("Basic CfC original saved-activity pager budget changed during envelope admission")
    def close_producer(self):
        token=_ENDING.set(self)
        try:self.promise.close()
        finally:_ENDING.reset(token)
    @contextmanager
    def child(self,owner):
        if _CHILD.get() is not None:raise RuntimeError("CfC projection scope cannot nest")
        token=_CHILD.set(owner)
        try:yield
        except BaseException:
            source=owner._active_source
            original=None if source is None else _SOURCE_FENCES.get(source)
            if original is not None and original[0]is self:self.pending_child=source
            raise
        finally:_CHILD.reset(token)
    def forward(self):
        self.prepare();self.require(bytes=True)
        d=self.origin[0];step=self.step
        state=self.state
        with _StorageTracker(self):
            if state is None:state=torch.zeros((self.inputs.shape[0],d.hidden_size),dtype=torch.float32,device="cpu")
            joined=torch.cat((self.inputs,state),dim=-1);self.joined=joined
        if step is not None and torch.is_grad_enabled():
            from .basic_liquid_learning import capture_cfc_guard
            with self.child(self.owner):self.guard=capture_cfc_guard(step,self,joined)
            with _StorageTracker(self):joined,state=_InputGate.apply(joined,state,step.autograd_trigger,self)
        # Never leave an outer Tracker/Fence across a native child Source or
        # its callback-owning binding. That Source may retain its inner modes
        # after a real resource-close ACK loss; only its own cleanup may pop.
        with self.child(self.origin[1][0]):raw=self.origin[1][0](joined)
        with _StorageTracker(self):candidate=torch.tanh(raw)
        with self.child(self.origin[1][1]):raw=self.origin[1][1](joined)
        with _StorageTracker(self):gate=torch.sigmoid(raw)
        with self.child(self.origin[1][2]):raw=self.origin[1][2](joined)
        with _StorageTracker(self):
            tau=torch.nn.functional.softplus(raw)+.1
            alpha=1.-torch.exp(-torch.as_tensor(self.elapsed,dtype=torch.float32,device="cpu")/tau)
            output=state+alpha*gate*(candidate-state)
        self.require(bytes=True);self.promise.bind(output);self.forward_complete=True
        if self.guard is not None:self.guard.forward_complete=True
        else:self.close_producer()
        key=id(output)
        def forgotten(reference):
            current=_RETURNED.get(key)
            if current is not None and current[0] is reference:_RETURNED.pop(key,None)
        reference=weakref.ref(output,forgotten)
        _RETURNED[key]=(reference,weakref.ref(self),activity_binding(output,allow_grad=step is not None),self.digest(output))
        self.joined=None
        if self.guard is None:self.retire_source_refs()
        return output
    def end_producer(self,step):
        if self.step is not step:raise RuntimeError("CfC retirement has another actual Step")
        if self not in _COMPLETED and not step._failed and self.gate is not None and self.gate() is not None:
            raise BasicOwnerCleanupPending(self,RuntimeError("CfC input/state backward frontier remains live"))
        self.close_producer()
        self.retire_source_refs()
    def retire_source_refs(self):
        # No further original-source compute is admitted. Keep only weak
        # output StorageImpl witnesses and the actual cleanup owner; retaining
        # input.grad here could otherwise pin our own returned adjoint forever.
        self.inputs,self.state,self.joined=None,None,None
        _ORIGINALS.pop(self,None)
        _FAMILIES.pop(self,None)
    def finish_retirement(self):
        if self.promise.lease is not None or self.promise.active:raise RuntimeError("CfC actual activity promise remains held")
        self.inputs,self.state,self.joined=None,None,None
        self.retired=True
        if self in self.view._frames:self.view._frames.remove(self)
        _ORIGINALS.pop(self,None)
        _FAMILIES.pop(self,None)
        for binding,frame in tuple(_BACKWARD_FRAMES.items()):
            if frame is self:_BACKWARD_FRAMES.pop(binding,None)
    def failed(self):
        self.close_producer()
        if self.pending_child is None and(self.step is None or self.guard is None):self.retire_source_refs()
        else:self.joined=None
        if self.step is not None:self.step.mark_failed()
    def retry_cleanup(self):
        if self.thread!=threading.get_ident()or _ACTIVE.get()is not None:
            raise RuntimeError("CfC exact cleanup cannot borrow an active/foreign thread")
        if self.pending_child is not None:
            source=self.pending_child;original=_SOURCE_FENCES.get(source)
            if original is not None and original[0]is not self:raise RuntimeError("CfC cleanup refuses a foreign child Source")
            source.close();self.pending_child=None
        if self.step is not None and not self.step._closed:
            self.step.retry_cleanup()
        else:
            for owner in self.origin[1]:owner.retry_cleanup()


class BasicCfCCell(torch.nn.Module):
    def __init__(self,key,declaration,children):
        if key is not _KEY or type(declaration) is not BasicCfCDeclaration:raise TypeError("Basic CfC has no arbitrary-owner constructor")
        super().__init__();self._frames=[]
        for role,child in zip(CFC_ROLES,children):self._modules[role]=child
        self.training=False
        _VIEWS[self]=declaration,tuple(children),self._modules,self._buffers,self._parameters,children[0]._policy
        require_basic_cfc(self)
    @property
    def input_size(self):return require_basic_cfc(self)[0].input_size
    @property
    def hidden_size(self):return require_basic_cfc(self)[0].hidden_size
    def train(self,mode=True):
        if mode is not False:raise RuntimeError("Basic CfC learning requires actual Basic Step")
        return super().train(False)
    def _apply(self,_fn):raise RuntimeError("Basic CfC movement needs its actual CPU activity adapter")
    def forward(self,inputs,state=None,elapsed=1.):
        original=require_basic_cfc(self)
        from .basic_native_factory import _OWNER_DOMAINS,require_basic_domain
        from .basic_learning import current_basic_learning_step
        domain=require_basic_domain(_OWNER_DOMAINS.get(original[1][0]));step=current_basic_learning_step(original[1][0])
        if step is None:
            domain.require_ready()
            if torch.is_grad_enabled():raise RuntimeError("CfC inference requires no_grad; do not silently drop derivatives")
        else:step.require_compute_entry(original[1][0])
        if (type(elapsed) not in(int,float) or not math.isfinite(elapsed) or elapsed<0
                or activity_binding(inputs,allow_grad=step is not None)[3]!=(inputs.shape[0],self.input_size)
                or state is not None and activity_binding(state,allow_grad=step is not None)[3]!=(inputs.shape[0],self.hidden_size)):
            raise ValueError("CfC needs exact CPUF32 batch/input/state and finite nonnegative elapsed")
        if _ACTIVE.get() is not None:raise RuntimeError("Basic CfC activity cannot recursively reenter")
        frame=_Frame(_KEY,self,inputs,state,float(elapsed),step,domain)
        token=_ACTIVE.set(frame)
        try:
            return frame.forward()
        except BaseException as error:
            frame.failed();error.retirement_owner=frame
            raise
        finally:_ACTIVE.reset(token)


def cfc_activity_data(view,output):
    """An actual returned state, detached DATA; never a resume/Root grant."""
    original=require_basic_cfc(view);entry=_RETURNED.get(id(output))
    frame=None if entry is None else entry[1]()
    if (frame is None or entry[0]() is not output or frame.view is not view or not frame.forward_complete
            or frame.retired or frame.step is not None and not frame.step._closed):
        raise TypeError("CfC activity persistence requires the actual completed returned state")
    if (activity_binding(output,allow_grad=frame.step is not None)!=entry[2] or frame.digest(output)!=entry[3]):
        raise BasicSourceIntegrityError("CfC returned state changed before its original DATA adoption")
    value=output.detach()
    return original[0],value,activity_binding(value),entry[3]


class _SavedState:
    """Privately retained activity DATA; no dispatch, RNG or resume grant."""
    def __init__(self,key,declaration,value,binding,digest):
        if key is not _KEY:raise TypeError("CfC activity DATA has no caller-issued verified flag")
        _SAVED[self]=declaration,value,binding,digest


def cfc_activity_records(domain,*,verify_bytes=True):
    from .basic_native_factory import require_basic_domain,_CFC_ACTIVITY_ORIGINS,_COMPONENT_ORIGINS
    require_basic_domain(domain)._require_origin()
    data=_CFC_ACTIVITY_ORIGINS.get(domain)
    if data is None or domain._cfc_activity is not data:raise BasicSourceIntegrityError("CfC DATA lost its actual retained map")
    component=_COMPONENT_ORIGINS[domain]
    if component[0]=="brain-v1":
        from .basic_native_factory import _BRAIN_PLANS
        declarations=tuple(request.declaration for request in _BRAIN_PLANS[domain][0].requests if request.kind=="cfc")
    elif component[0]=="cfc-v1":declarations=component[3]
    else:
        if data:raise BasicSourceIntegrityError("Non-CfC component acquired foreign recurrent DATA")
        return ()
    records=[]
    for declaration in declarations:
        entry=data.get(declaration.module_name)
        if entry is None:continue
        saved=_SAVED.get(entry)
        if type(entry) is not _SavedState or saved is None or saved[0] is not declaration:
            raise BasicSourceIntegrityError("CfC activity DATA lost its actual private original declaration")
        _d,value,binding,digest=saved
        view=domain._nodes.get(declaration.module_name)
        if (require_basic_cfc(view)[0]is not declaration or activity_binding(value)!=binding
                or binding[3]!=(binding[3][0],declaration.hidden_size)
                or verify_bytes and _digest_with_owner(require_basic_cfc(view)[1][0],value)!=digest):
            raise BasicSourceIntegrityError("CfC original adopted recurrent DATA changed")
        records.append((entry,)+saved)
    if len(records)!=len(data):raise BasicSourceIntegrityError("CfC DATA includes another undeclared state path")
    return tuple(records)


def _digest_with_owner(owner,value):
    owner._require_window()
    return logical_digest(value,owner._window,owner._window_address)


def adopt_cfc_activity(domain,view,output):
    from .basic_native_factory import require_basic_domain,_CFC_ACTIVITY_ORIGINS
    require_basic_domain(domain).require_ready()
    origin=require_basic_cfc(view)
    if domain._nodes.get(origin[0].module_name)is not view:raise TypeError("CfC DATA has another actual component view")
    entry=_RETURNED.get(id(output));frame=None if entry is None else entry[1]()
    if frame is None or frame.domain is not domain:raise TypeError("CfC DATA has another original execution domain")
    domain._busy=True
    try:
        cfc_activity_records(domain)
        declaration,value,binding,digest=cfc_activity_data(view,output)
        _CFC_ACTIVITY_ORIGINS[domain][declaration.module_name]=_SavedState(_KEY,declaration,value,binding,digest)
        return value
    finally:domain._busy=False


def clear_cfc_activity(domain):
    """Drop only this domain's exact DATA refs before owned lease cleanup."""
    from .basic_native_factory import _CFC_ACTIVITY_ORIGINS
    actual=_CFC_ACTIVITY_ORIGINS.get(domain)
    if actual is not None:actual.clear()


def restore_cfc_activity(domain,records,reader,guard):
    """Verified existing MSS role -> new DATA allocations with real custody."""
    from .basic_native_state import require_basic_restore_guard
    from .basic_native_factory import _CFC_ACTIVITY_ORIGINS
    require_basic_restore_guard(guard,domain)
    for declaration,key,shape,digest in records:
        require_basic_restore_guard(guard,domain)
        cfc_activity_records(domain)
        owner=require_basic_cfc(domain._nodes[declaration.module_name])[1][0]
        promise=_RestoredActivity(_KEY,owner) # Retained before canonical quota.
        try:
            amount=_safe_bytes(2*shape[0]*shape[1]*4+65536+8192)
            T._reserve(promise,amount,"Basic CfC existing-MSS restored activity DATA")
            guard.require();cfc_activity_records(domain)
            value=torch.empty(shape,dtype=torch.float32,device="cpu")
            promise.bind(value)
            guard.require();cfc_activity_records(domain)
            reader.copy_into(key,value,on_chunk=lambda *_args:guard.require())
            guard.require();cfc_activity_records(domain)
            if _digest_with_owner(owner,value)!=digest:
                raise BasicSourceIntegrityError("CfC restored activity differs from original selected DATA digest")
            _CFC_ACTIVITY_ORIGINS[domain][declaration.module_name]=_SavedState(
                _KEY,declaration,value,activity_binding(value),digest)
        finally:promise.close()


from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
