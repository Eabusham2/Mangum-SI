"""Fresh native birth -> actual admitted device placement, never a load plan.

The real Brain constructor runs its existing canonical CPU source. Its
actual constructor/birth RETURN is required before existing Single/Composite
adapters place buffers and host activity on the originally requested device.
No saved FD, checkpoint, parent receipt or CPU execution fallback is invented.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import inspect
from pathlib import Path
import threading
import weakref

import torch


_CONSTRUCTOR=ContextVar("ultra_actual_fresh_native_constructor",default=None)
_FINISHING=ContextVar("ultra_actual_fresh_native_constructor_return",default=None)
_STAGES,_ORIGINS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_CLAIMS,_BIRTHS=weakref.WeakKeyDictionary(),weakref.WeakKeyDictionary()
_DOMAINS=weakref.WeakKeyDictionary()
_CUSTODY=set()
_FIELD="_ultra_fresh_native_device_source"


@contextmanager
def fresh_constructor_scope(brain,method,*,loading,connected,guard):
    from .brain import AdaptiveBrain
    if(guard is not AdaptiveBrain.__init__.__wrapped__ or guard.__wrapped__ is not method):
        raise RuntimeError("fresh constructor scope needs its actual existing Brain guard")
    if _CONSTRUCTOR.get()is not None and not loading:
        raise RuntimeError("fresh native constructors cannot overlap; typed private loading remains nested")
    token=_CONSTRUCTOR.set((brain,method,bool(loading),connected,guard))
    try:yield
    finally:_CONSTRUCTOR.reset(token)


class UltraFreshDeviceSource:
    def require_native_construction(self,policy,owner_id,directory):
        original=_ORIGINS.get(self);context=_CONSTRUCTOR.get()
        if(original is None or context is None or context[0]is not original[0]()or context[2]
                or policy is not original[1]or str(policy.execution_device)!=str(original[2])
                or owner_id!=original[0]().brain_id or _CLAIMS.get(self)is not None
                or Path(directory).resolve()!=original[0]()._live_paging_cache_directory.resolve()/
                    ("ultra-connected-bridge"if context[3]is not None else"ultra-native")):
            raise RuntimeError("fresh canonical construction has no original unused requested-device source")
        from .ultra_native_brain_host import UltraNativeBrainHost
        frame=inspect.currentframe()
        try:
            caller=None if frame is None else frame.f_back
            if caller is None or caller.f_code is not UltraNativeBrainHost.__init__.__code__:
                raise RuntimeError("fresh source claims only the actual original native constructor")
            host=caller.f_locals.get("self")
            if type(host)is not UltraNativeBrainHost:raise TypeError("fresh source cannot claim another native host")
            _CLAIMS[self]=host  # Private custody BEFORE its FIRST resource effect/public mirror.
            self.claimed=host
        finally:del frame


def begin_fresh_device_source(brain,target,backend):
    context=_CONSTRUCTOR.get()
    if(context is None or context[0]is not brain or context[2]or _STAGES.get(brain)is not None
            or str(brain.resource_policy.execution_device)!=str(torch.device(target))):
        raise RuntimeError("fresh native device construction needs its actual requested qualified target")
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        if caller is None or caller.f_code is not context[1].__code__ or caller.f_locals.get("self")is not brain:
            raise RuntimeError("fresh device staging belongs only to the actual Brain constructor")
    finally:del frame
    from .optional_native_execution import ultra_native_target
    qualified = ultra_native_target(brain.resource_policy, target)
    if torch.device(target)!=qualified or backend!=qualified.type:
        raise RuntimeError("fresh native device construction needs its actual requested qualified target")
    source=UltraFreshDeviceSource();source.claimed=source.host=source.root=None
    source.thread=threading.get_ident()
    _ORIGINS[source]=(weakref.ref(brain),brain.resource_policy,torch.device(target),backend,brain.config,source.thread)
    _STAGES[brain]=source;_CUSTODY.add(source);brain.__dict__[_FIELD]=source
    return torch.device("cpu")


def fresh_native_construction_source(brain):
    source=_STAGES.get(brain)
    if source is None:return None
    original=_ORIGINS.get(source);context=_CONSTRUCTOR.get()
    if(original is None or original[0]()is not brain or original[1]is not brain.resource_policy
            or str(brain.resource_policy.execution_device)!=str(original[2])
            or original[4]is not brain.config or original[5]!=threading.get_ident()
            or context is None or context[0]is not brain or context[2]or brain.__dict__.get(_FIELD)is not source):
        raise RuntimeError("fresh native source lost its actual original constructor/host binding")
    return source


def bind_fresh_native_birth(brain,host,root):
    source=fresh_native_construction_source(brain)
    if source is None:return
    from .ultra_native_brain_host import UltraNativeBrainHost,construct_brain_modules
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_connected_birth import construct_connected_source_forest
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        if(caller is None or caller.f_code not in(construct_brain_modules.__code__,construct_connected_source_forest.__code__)
                or caller.f_locals.get("brain")is not brain):
            raise RuntimeError("fresh birth binds only its genuine native constructor RETURN")
    finally:del frame
    native=host.bridge_host if type(host)is UltraConnectedBrainHost else host
    if(type(native)is not UltraNativeBrainHost or _CLAIMS.get(source)is not native or source.claimed is not native or host._closed
            or host.resources.policy is not brain.resource_policy or host.result.module is not root
            or native.result is None or native.result._closed):
        raise RuntimeError("fresh device source has no actual returned original birth/forest")
    if type(host)is UltraNativeBrainHost:
        from .ultra_source_initialization import require_native_source_birth_return
        require_native_source_birth_return(host,root,brain.config,brain.resource_policy)
    _BIRTHS[source]=host,root,native
    domain=host.result.registry_domain
    for value in getattr(domain,"domains",(domain,)):_DOMAINS[value]=weakref.ref(source)
    _DOMAINS[domain]=weakref.ref(source)
    source.host,source.root=host,root


def finish_fresh_device_source(brain,method):
    source=_STAGES.get(brain)
    if source is None:return
    fresh_native_construction_source(brain)
    context=_CONSTRUCTOR.get();original=_ORIGINS[source]
    frame=inspect.currentframe()
    try:
        caller=None if frame is None else frame.f_back
        if(caller is None or caller.f_code is not context[4].__code__ or caller.f_locals.get("self")is not brain
                or "result"not in caller.f_locals):
            raise RuntimeError("fresh placement needs the actual enclosing constructor RETURN point")
    finally:del frame
    birth=_BIRTHS.get(source)
    if(context[1]is not method or birth is None or source.host is not birth[0]or source.root is not birth[1]
            or source.host is not brain.__dict__.get("_ultra_native_host")or source.root is not source.host.result.module):
        raise RuntimeError("fresh target placement requires its actual enclosing constructor RETURN")
    token=_FINISHING.set((source,brain,method))
    try:
        from .ultra_complete_device import prepare_fresh_host_device
        prepare_fresh_host_device(source,brain,original[2],original[3])
    finally:_FINISHING.reset(token)
    _retire(brain,source)


def require_fresh_device_return(source,brain):
    value=_FINISHING.get();original=_ORIGINS.get(source)
    if(value is None or value[0]is not source or value[1]is not brain or original is None
            or _STAGES.get(brain)is not source or source.host is not brain.__dict__.get("_ultra_native_host")
            or original[0]()is not brain or original[1]is not brain.resource_policy or source.thread!=threading.get_ident()):
        raise RuntimeError("fresh host placement has no actual native birth/constructor RETURN")
    return source.host


def _retire(brain,source):
    if brain.__dict__.get(_FIELD)is source:brain.__dict__.pop(_FIELD)
    _STAGES.pop(brain,None);_ORIGINS.pop(source,None);_CUSTODY.discard(source)
    _CLAIMS.pop(source,None);_BIRTHS.pop(source,None)
    for domain,reference in tuple(_DOMAINS.items()):
        if reference()is source:_DOMAINS.pop(domain,None)
    source.claimed=source.host=source.root=None


def retire_fresh_device_source(brain):
    source=_STAGES.get(brain)
    if source is None:return
    original=_ORIGINS.get(source)
    if original is None or original[0]()is not brain or original[5]!=threading.get_ident():
        raise RuntimeError("fresh device cleanup cannot replace its actual original owner/thread")
    birth=_BIRTHS.get(source)
    host=birth[0]if birth is not None else _CLAIMS.get(source)
    if host is not None and not host._closed:host.close()
    _retire(brain,source)


def fresh_device_pending(brain):return _STAGES.get(brain)is not None


def require_fresh_device_visible(brain):
    if _STAGES.get(brain)is not None:
        from .ultra_temporal import UltraTemporalPause
        raise UltraTemporalPause("fresh canonical construction awaits its actual requested-device placement RETURN")


def require_fresh_module_visible(root):
    domain=root.__dict__.get("_ultra_native_registry_domain")
    reference=None if domain is None else _DOMAINS.get(domain)
    source=None if reference is None else reference()
    if source is not None and source in _ORIGINS:
        from .ultra_temporal import UltraTemporalPause
        raise UltraTemporalPause("fresh native module is not executable before actual device publication")
