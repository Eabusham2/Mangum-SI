"""Unpublished canonical host placement and exact app-field retirement.

This is not a model conversion: native learned authorities stay packed in
their original CPU/disk owners. Only declared fixed/activity destinations and
restored host working state move to the already requested admitted device.
"""
from __future__ import annotations

import hashlib
import threading
import weakref
from contextlib import ExitStack, contextmanager

import torch

from .ultra_host_activity_state import host_tensor_leaves, _tensor_chunks, _DTYPES, _lifecycle, _generator, canonical
from .ultra_state_store import VerifiedBlob


_FIELD = "_ultra_restored_host_device_owner"
_FRESH_FIELD="_ultra_fresh_host_device_owner"
_CANDIDATE_CUSTODY=weakref.WeakKeyDictionary()
_CANDIDATE_RETIRED=weakref.WeakSet()


def _candidate_custody(owner):
    original=_CANDIDATE_CUSTODY.get(owner)
    if(original is None or original[2]!=threading.get_ident()or owner.candidates is not original[0]):
        raise ValueError("native host placement lost its original candidate-dictionary custody")
    return original[0],original[1]


def _require_candidate_image(owner,candidates,returned,*,pending=False):
    actual,images=_candidate_custody(owner)
    if actual is not candidates or images is not returned:
        raise ValueError("native host placement cannot adopt another candidate return-image")
    count=len(returned)-(1 if pending else 0)
    if count<0 or len(candidates)!=count:
        raise ValueError("native host placement changed its original returned-field frontier")
    from .ultra_device_tensor_state import _descriptor
    for index,(path,value)in enumerate(candidates.items()):
        expected,target,device,binding=returned[index]
        if(path!=expected or value is not target or str(target.device)!=device or _descriptor(target)[1]!=binding):
            raise ValueError("native host placement replaced an actual allocator-return field")


def _copy_host_candidates(owner,adapter,brain,host,target,candidates,returned,purpose):
    from .ultra_device_tensor_state import _descriptor
    _require_candidate_image(owner,candidates,returned)
    for path,value in host_tensor_leaves(brain,host):
        _require_candidate_image(owner,candidates,returned)
        candidate=adapter.allocator.from_cpu(value,device=target,purpose=purpose+"/".join(path))
        # This private record retains the actual RETURN before inspecting
        # any callback-reachable mirror or publishing its dictionary slot.
        returned.append((path,candidate,str(candidate.device),_descriptor(candidate)[1]))
        _require_candidate_image(owner,candidates,returned,pending=True)
        candidates[path]=candidate
        _require_candidate_image(owner,candidates,returned)


def _clear_host_candidates(owner):
    candidates,returned=_candidate_custody(owner)
    # A failed final dictionary store may leave only an authentic returned
    # prefix. Never clear/release a replacement dictionary or foreign value.
    if len(candidates)>len(returned):raise ValueError("host cleanup found unissued candidate fields")
    for (path,value),(expected,target,_device,_binding)in zip(candidates.items(),returned):
        if path!=expected or value is not target:raise ValueError("host cleanup cannot discard foreign candidate fields")
    candidates.clear();returned.clear()


def _signature(brain, host):
    from .ultra_connected_host import UltraConnectedBrainHost
    native=host.bridge_host if type(host)is UltraConnectedBrainHost else host
    result = []
    for path, value in host_tensor_leaves(brain, host):
        if value.device.type != "cpu": raise ValueError("canonical host source was already placed outside its exact restore")
        digest = hashlib.sha256()
        for chunk in _tensor_chunks(value, 65536): digest.update(chunk)
        result.append((path, id(value), value._version, str(value.dtype), tuple(value.shape), digest.digest()))
    _owner, lifecycle = _lifecycle(brain)
    private = []
    for value in (_generator(native.result.registry_domain.generator),native.backend.private_rng_state()):
        digest = hashlib.sha256()
        for chunk in _tensor_chunks(value, 65536): digest.update(chunk)
        private.append(digest.digest())
    return (tuple(result), hashlib.sha256(canonical([lifecycle, brain.workspace_items])).digest(),
        tuple(private),native.backend.committed_counter)


def _record_for(activity, path):
    if path == ("rng", "growth"): return activity["growthRng"]
    if path == ("rng", "constructor"): return activity["constructorRng"]
    if path == ("host", "liquid"): return activity["liquid"]
    if path[1] == "working": return activity["working"][int(path[2])]
    if path[1] == "afterimage": return activity["afterimages"][int(path[2])]
    if path[1] == "starter": return activity["starter"][path[2]]
    raise ValueError("unmapped restored host tensor address")


class _RestoredHostDeviceOwner:
    def __init__(self, plan):
        self.plan, self.brain, self.host = plan, plan.brain, plan.host
        self.thread, self.active, self.committed = threading.get_ident(), True, False
        self.candidates, self.lease = {}, None
        self.reader=None
        _CANDIDATE_CUSTODY[self]=(self.candidates,[],self.thread)

    def close(self):
        if self.thread != threading.get_ident(): raise RuntimeError("host placement retirement belongs to another thread")
        if self in _CANDIDATE_RETIRED:return
        if self.committed and not getattr(self.host, "_ultra_app_fields_retired", False):
            self.retire_app_fields()
            return
        if self.reader is not None:self.reader.retry_cleanup();self.reader=None
        _clear_host_candidates(self)
        if self.lease is not None:
            self.lease.release(); self.lease = None
        # Actual device storage leases follow genuine remaining aliases. A
        # still-retained output/view keeps its charge and makes this retryable.
        adapter = getattr(self.host, "_device_adapter", None)
        if adapter is not None: adapter.retry_cleanup()
        _CANDIDATE_RETIRED.add(self)
        self.active = False
        _CANDIDATE_CUSTODY.pop(self,None)

    def retire_app_fields(self):
        brain, host = self.brain, self.host
        field=_FRESH_FIELD if type(self)is _FreshHostDeviceOwner else _FIELD
        if (brain.__dict__.get(field) is not self or brain.__dict__.get("_ultra_native_host") is not host
                or self.thread != threading.get_ident() or not self.committed):
            raise ValueError("host device retirement has no exact published private placement owner")
        if not self.active: return
        if getattr(host, "_ultra_app_fields_retired", False):
            self.close(); return
        adapter = getattr(host, "_device_adapter", None)
        if adapter is None or not adapter.prepared or adapter.host is not host:
            raise ValueError("host device retirement has no exact prepared native adapter")
        leaves = host_tensor_leaves(brain, host)
        if any(value.device.type != "cpu" and not adapter.allocator.owns_storage(value) for _path, value in leaves):
            raise ValueError("host fields contain an unowned accelerator storage")
        # No callbacks between validation and withdrawing the closed app's
        # references. Independently returned output tensors are not touched.
        brain.liquid_state = None
        brain.working_memory = []
        brain.workspace_items = []
        brain.memory_lifecycle.afterimage_vectors = []
        brain.memory_lifecycle.afterimage_items = []
        for name in ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache"):
            setattr(brain, name, None)
        host._ultra_app_fields_retired = True
        self.close()


class _FreshHostDeviceOwner(_RestoredHostDeviceOwner):
    """Actual new-birth placement lifetime; never a saved-source capability."""
    def __init__(self,source,brain,host):
        self.plan,self.brain,self.host=source,brain,host
        self.thread,self.active,self.committed=threading.get_ident(),True,False
        self.candidates,self.lease={},None
        self.reader=None
        _CANDIDATE_CUSTODY[self]=(self.candidates,[],self.thread)


def _verify_host_placement(owner,adapter,source,brain,host,candidates,returned):
    """Original CPU bytes -> actual owned target bytes, bounded native reads."""
    from .ultra_device_tensor_state import UltraDeviceTensorFamily, _descriptor
    owner_type,allocator=type(owner),adapter.allocator
    _require_candidate_image(owner,candidates,returned)
    bindings=tuple(returned)
    records=tuple((path,value)for path,value,_device,_binding in bindings)

    def require_current():
        # These originals are held by this lexical verification, not by a
        # mutable owner mirror that a real admission/release callback can
        # replace and subsequently reseal.
        _require_candidate_image(owner,candidates,returned)
        if(type(owner)is not owner_type or owner.plan is not source or owner.brain is not brain
                or owner.host is not host or owner.candidates is not candidates
                or adapter.host is not host or adapter.allocator is not allocator
                or brain.__dict__.get("_ultra_native_host")is not host
                or tuple(candidates)!=tuple(path for path,_value in records)):
            raise ValueError("native host placement replaced its original source/candidate custody")
        if owner_type is _FreshHostDeviceOwner:
            from .ultra_fresh_device import require_fresh_device_return
            if require_fresh_device_return(source,brain)is not host:
                raise ValueError("fresh placement changed its actual constructor-return source")
        elif owner_type is _RestoredHostDeviceOwner:
            source._require_live(host)
            if source.brain is not brain or source.host is not host:
                raise ValueError("restored placement changed its actual selected source")
        else:raise ValueError("native host placement has another owner type")
        for path,value,device,binding in bindings:
            if(candidates[path]is not value or str(value.device)!=device
                    or _descriptor(value)[1]!=binding or not allocator.owns_storage(value)):
                raise ValueError("native host placement changed an original addressed target binding")

    require_current()
    family=UltraDeviceTensorFamily(host.resources.hooks(),records,chunk_bytes=65536)
    owner.reader=family  # Retain the real reader BEFORE __enter__/RCC may fail.
    with family,family.validation_window():
        require_current()
        if owner.reader is not family:raise ValueError("native host placement replaced its original device reader")
        sources=host_tensor_leaves(brain,host)
        if tuple(path for path,_value in sources)!=tuple(path for path,_value in records):
            raise ValueError("native host target placement changed its original addressed source inventory")
        for path,value in sources:
            target=candidates[path]
            if(target.dtype!=value.dtype or tuple(target.shape)!=tuple(value.shape)
                    or not adapter.allocator.owns_storage(target)):
                raise ValueError("native host target has no actual matching device geometry/storage lease")
            expected=hashlib.sha256()
            for chunk in _tensor_chunks(value,65536):expected.update(chunk)
            if family.digest(target)!=expected.hexdigest():
                raise ValueError("native host target bytes differ from the actual original CPU source")
            require_current()
        family.assert_closure(tuple(candidates.items()))
        require_current()
    require_current()
    if owner.reader is not family:raise ValueError("native host placement replaced its retiring device reader")
    owner.reader=None  # Actual original family close RETURN only.
    return require_current


def prepare_fresh_host_device(source,brain,target,backend):
    from .ultra_fresh_device import require_fresh_device_return
    from .ultra_native_brain_host import UltraNativeBrainHost
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_native_device import UltraNativeDeviceAdapter
    from .optional_native_execution import ultra_native_target
    host=require_fresh_device_return(source,brain)
    target=ultra_native_target(host.resources.policy,target)
    if brain.device.type!="cpu"or backend!=target.type or brain.__dict__.get(_FRESH_FIELD)is not None:
        raise ValueError("fresh native placement requires its untouched canonical source and original qualified target")
    owner=_FreshHostDeviceOwner(source,brain,host)
    brain.__dict__[_FRESH_FIELD]=owner  # Actual cleanup custody BEFORE any device/metadata admission.
    candidates,returned=_candidate_custody(owner)
    try:
        before=_signature(brain,host)
        _require_candidate_image(owner,candidates,returned)
        owner.lease=host.resources.reserve_ram(262144+len(before[0])*2048,"Ultra fresh native target placement metadata")
        _require_candidate_image(owner,candidates,returned)
        if type(host)is UltraNativeBrainHost:
            adapter=UltraNativeDeviceAdapter(host).prepare()
        elif type(host)is UltraConnectedBrainHost:
            adapter=host._device_adapter;adapter.prepare()
        else:raise TypeError("fresh target source has another actual native host")
        _require_candidate_image(owner,candidates,returned)
        with adapter.domain_activity():
            _copy_host_candidates(owner,adapter,brain,host,target,candidates,returned,"Ultra exact fresh host ")
            require_candidates=_verify_host_placement(owner,adapter,source,brain,host,candidates,returned)
            if _signature(brain,host)!=before:raise ValueError("fresh source changed during its actual requested target admission")
            liquid=candidates[("host","liquid")]
            working=[candidates[("host","working",str(index))]for index in range(len(brain.working_memory))]
            afterimages=[candidates[("host","afterimage",str(index))]for index in range(len(brain.memory_lifecycle.afterimage_vectors))]
            starter={name:candidates[("host","starter",name)]for name in
                ("_starter_action_language_cache","_starter_action_internal_cache","_starter_action_target_cache")if getattr(brain,name)is not None}
            require_candidates()
            owner.committed=True
            brain.liquid_state,brain.working_memory=liquid,working
            brain.memory_lifecycle.afterimage_vectors=afterimages
            for name,value in starter.items():setattr(brain,name,value)
            brain.device,brain.device_backend=liquid.device,target.type
            brain._native_backend_residency.update(actualBackend=target.type,deviceActivityAllocationVerified=True,
                canonicalConstructionPendingTarget=None,cpuFallback=False)
            _clear_host_candidates(owner)
        return owner
    except BaseException as error:
        error.retirement_owner=owner
        raise


def prepare_restored_host_device(plan, activity):
    from .ultra_private_restore import UltraCompleteRestorePlan
    from .ultra_connected_restore import UltraConnectedRestorePlan
    from .ultra_native_device import UltraNativeDeviceAdapter
    if type(plan)not in(UltraCompleteRestorePlan,UltraConnectedRestorePlan):
        raise ValueError("accelerator restore needs its exact selected complete-parent capability")
    plan._require_live(plan.host)
    brain, host = plan.brain, plan.host
    if (not plan._memory_adopted or plan._target_device is None
            or brain.device.type != "cpu" or host.resources.policy is not plan._target_policy
            or brain.__dict__.get(_FIELD) is not None):
        raise ValueError("restored host placement is not its untouched canonical CPU stage")
    from .optional_native_execution import ultra_native_target
    target=ultra_native_target(host.resources.policy,plan._target_device)
    if plan._target_backend != target.type:
        raise ValueError("restored host placement changed its original qualified target")
    owner = _RestoredHostDeviceOwner(plan)
    candidates,returned=_candidate_custody(owner)
    try:
        before = _signature(brain, host)
        _lifecycle_owner, lifecycle = _lifecycle(brain)
        if canonical([lifecycle, brain.workspace_items]) != canonical([activity["lifecycle"], activity["workspaceItems"]]):
            raise ValueError("restored host lifecycle/source metadata differs from its complete parent")
        # Validate exact saved bytes too, not merely a self-consistent mutated
        # CPU staging image. VerifiedBlob reads own bounded RAM admission.
        native=host.bridge_host if type(plan)is UltraConnectedRestorePlan else host
        saved_leaves = (*host_tensor_leaves(brain,host),(("rng","growth"),_generator(native.result.registry_domain.generator)),
            (("rng","constructor"),native.backend.private_rng_state()))
        if native.backend.committed_counter != activity["constructorCounter"]:
            raise ValueError("restored private construction counter differs from its complete parent")
        for path, value in saved_leaves:
            record = _record_for(activity, path)
            if record is None or tuple(record["shape"]) != tuple(value.shape) or _DTYPES[record["dtype"]] != value.dtype:
                raise ValueError("restored host source geometry differs from its complete parent")
            expected, actual = hashlib.sha256(), hashlib.sha256()
            data = record["data"]
            for chunk in data.iter_chunks() if type(data) is VerifiedBlob else (data,): expected.update(chunk)
            for chunk in _tensor_chunks(value, 65536): actual.update(chunk)
            if expected.digest() != actual.digest(): raise ValueError("restored host CPU bytes differ from the selected complete parent")
        _require_candidate_image(owner,candidates,returned)
        owner.lease = host.resources.reserve_ram(262144 + len(before[0]) * 2048, "Ultra canonical host placement metadata and bounded source read")
        _require_candidate_image(owner,candidates,returned)
        if type(plan)is UltraConnectedRestorePlan:
            from .ultra_connected_device import UltraConnectedDeviceCoordinator
            adapter=host._device_adapter
            if type(adapter)is not UltraConnectedDeviceCoordinator or adapter.host is not host:
                raise ValueError("connected target restore lost its actual constructor-issued device coordinator")
            adapter.prepare(_canonical_source=plan)
        else:adapter=UltraNativeDeviceAdapter(host).prepare()
        _require_candidate_image(owner,candidates,returned)
        with adapter.domain_activity():
            _copy_host_candidates(owner,adapter,brain,host,plan._target_device,candidates,returned,"Ultra exact restored host ")
            require_candidates=_verify_host_placement(owner,adapter,plan,brain,host,candidates,returned)
            liquid = candidates[("host", "liquid")]
            working = [candidates[("host", "working", str(index))] for index in range(len(brain.working_memory))]
            afterimages = [candidates[("host", "afterimage", str(index))]
                for index in range(len(brain.memory_lifecycle.afterimage_vectors))]
            starter = {name: candidates[("host", "starter", name)] for name in
                ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache")
                if getattr(brain, name) is not None}
            if _signature(brain, host) != before:
                raise ValueError("restored host source changed during admitted accelerator placement")
            require_candidates()
            # All allocation/callback work has finished. Publish only the
            # prevalidated exact addressed state before the app is visible.
            brain.__dict__[_FIELD] = owner
            owner.committed = True  # Local host publication phase, never a brain.json fate claim.
            brain.liquid_state, brain.working_memory = liquid, working
            brain.memory_lifecycle.afterimage_vectors = afterimages
            for name, value in starter.items(): setattr(brain, name, value)
            brain.device, brain.device_backend = brain.liquid_state.device, target.type
            brain._native_backend_residency.update(actualBackend=target.type, deviceActivityAllocationVerified=True,
                canonicalRestorePendingTarget=None)
            _clear_host_candidates(owner)
        return owner
    except BaseException as error:
        error.retirement_owner = owner
        raise


def retire_restored_host_device(brain):
    owner = brain.__dict__.get(_FIELD)or brain.__dict__.get(_FRESH_FIELD)
    if owner is None: return
    if type(owner)not in(_RestoredHostDeviceOwner,_FreshHostDeviceOwner)or owner.brain is not brain:
        raise ValueError("host GPU retirement cannot use a caller-supplied marker")
    if owner.committed:owner.retire_app_fields()
    else:owner.close()


@contextmanager
def checkpoint_source_fence(brain, host, neural, accepted):
    """Collective original-GPU freeze before ANY family admission callback."""
    if torch.device(getattr(brain, "device", "cpu")).type == "cpu":
        yield
        return
    from .ultra_app_activity import native_activity_scope
    from .ultra_native_neural_state import neural_tensor_leaves
    from .ultra_host_activity_state import iter_host_tensor_leaves
    from .ultra_working_continuation import accepted_working_tensor_leaves
    from .ultra_device_tensor_state import freeze_device_tensors
    from .ultra_complete_pending import pending_source, pending_tensor_leaves
    def leaves():
        yield from iter_host_tensor_leaves(brain,host)
        # The neural reader retains its own existing 4096-leaf bound. Do
        # not combine that bounded family with all host/cursor metadata.
        yield from neural_tensor_leaves(neural)
        if accepted is not None:yield from accepted_working_tensor_leaves(accepted)
        pending=pending_source(brain)
        if pending is not None:yield from pending_tensor_leaves(pending)
    with native_activity_scope(brain),ExitStack()as held:
        batch=[]
        for _path,value in leaves():
            if value.device.type=="cpu":continue
            batch.append(value)
            if len(batch)==4096:
                held.enter_context(freeze_device_tensors(host.resources.hooks(),tuple(batch)));batch.clear()
        if batch:held.enter_context(freeze_device_tensors(host.resources.hooks(),tuple(batch)))
        yield


def enter_checkpoint_validation_windows(scopes, brain, *boundaries):
    """All prepared families share one actual final allocator envelope."""
    gpu = torch.device(getattr(brain, "device", "cpu")).type != "cpu"
    for boundary in boundaries:
        if boundary is None: continue
        window = getattr(boundary, "validation_window", None)
        if callable(window): scopes.enter_context(window())
        elif gpu: raise RuntimeError("GPU final CAS lacks an exact prepared family validation window")


__all__ = ["prepare_restored_host_device", "retire_restored_host_device", "checkpoint_source_fence", "enter_checkpoint_validation_windows"]
