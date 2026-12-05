"""Closed joint Ultra projection, STDP and exact router-activity boundary.

This deliberately has a new format. A projection-only checkpoint cannot stand
in for the independent recurrent contacts, timing traces or LIF state. It is
still not a complete brain checkpoint: workspace/cursor/sampler state and the
growth RNG are not covered, and unrecognized persistent auxiliaries refuse.

All learned and typed activity locks have one shared order, followed by registry
domain locks. Admission callbacks see every participating owner fenced. Restore
stages all readers/arrays before a callback-free, all-or-none pointer exchange;
retirement happens afterwards and retains typed, retryable ownership on failure.
"""
from __future__ import annotations

from array import array
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from gc import get_referents
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import uuid

import torch
from torch import nn

from . import ultra_native_checkpoint as projection
from .ultra_native_factory import OWNER_REGISTRY, RECURRENCE_REGISTRY, REGISTRY_DOMAIN
from .ultra_native_rollback import _stream_paged_leaves, _stream_owner, _stream_matrix, _stream_buffer, _Admission
from .ultra_state_store import UltraStateStore, VerifiedBlob, StatePointer, UltraStateCommitUncertain, ByteSource, _prepare_cache_directory
from .ultra_temporal import ResourceHooks
from .ultra_torch import UltraTorchMatrixOwner
from .ultra_spiking import UltraSTDPSynapses
from .spiking import LIFPopulation, AssociativeSpikingRouter
from .ultra_torch_cortex import UltraCorticalControlOwner, UltraTorchCorticalRegion, CORTICAL_ROLES, CONTROL_NAMES
from .ultra_native_cortical_ownership import CORTICAL_REGISTRY, cortical_plan
from . import ultra_native_auxiliary as auxiliary


FORMAT = "omni-ultra-native-neural-state"
VERSION = 2
_MAX = (1 << 63) - 1
_FIELDS = {"format", "version", "ownerScope", "revision", "projections", "recurrences", "cortical", "activity", "views"}
_ENTRY = {"ownerId", "paths", "state"}
_ACTIVITY_KEY = "_ultra_native_activity_key"
_ACTIVITY_LOCK = "_ultra_native_activity_lock"
_FENCE = "_ultra_native_neural_state_fence"
_ROUTER_FIELDS = {"active_prefix_neurons": ("int64", ()), "region_ends": ("int64", None)}
_LIF_FIELDS = {"membrane": ("float32", None), "spike_count": ("float32", None)}
_RECURRENT_FIELDS = ("_blocks", "_next_layer", "_buffers", "_metadata", "mutation_revision",
    "learning_rate", "pre_decay", "post_decay", "a_plus", "a_minus", "metaplasticity_rate")
_CORTICAL_FIELDS = ("codes", "remainders", "revision", "learning_rate", "_resident_lease")
_UNSUPPORTED_REGISTRIES = ("_ultra_native_substrate_registry",)
_UNSUPPORTED_MARKERS = ("_ultra_native_substrate",)


class UltraNativeNeuralStateError(ValueError): pass


class UltraNativeNeuralCleanupError(RuntimeError):
    def __init__(self, count, *, committed, owner, operation_error=None, receipt=None):
        self.pending_retirements, self.committed, self.retirement_owner = count, committed, owner
        self.operation_error, self.receipt = operation_error, receipt
        super().__init__(f"Ultra joint neural state retains {count} cleanup actions; committed={committed}")


@dataclass
class _Closure:
    projections: tuple
    recurrences: tuple
    activity: tuple
    projection_paths: tuple
    recurrence_paths: tuple
    activity_paths: tuple
    activity_configuration: tuple
    views: tuple
    edges: tuple
    domains: tuple
    cortical: tuple = ()
    cortical_paths: tuple = ()
    ownership: object = None
    nap_levels: tuple = ()

    def owner_key(self, owner):
        if self.ownership is None: return owner.owner_id
        return json.dumps(self.ownership.qualified_address(owner), separators=(",", ":"))

    def activity_key(self, module):
        if self.ownership is None: return module.__dict__[_ACTIVITY_KEY]
        return json.dumps(self.ownership.activity_address(module), separators=(",", ":"))

    def snapshot_header(self):
        return ({"version": VERSION} if self.ownership is None else
            {"version": 3, "connectedOwnership": self.ownership.descriptor()})

    def identity(self):
        return (tuple(id(item) for item in self.projections), tuple(id(item) for item in self.recurrences),
            tuple(id(item) for item in self.activity), self.projection_paths, self.recurrence_paths,
            self.activity_paths, self.activity_configuration, self.views, self.edges,
            tuple(id(owner) for owner in self.cortical), self.cortical_paths,
            tuple((id(domain), domain.mutation_revision) for domain in self.domains), id(self.ownership))


@dataclass
class _Retired:
    resource: object
    payload: object = None
    close: bool = False


@dataclass(frozen=True)
class _StreamedNeuralSaveBoundary:
    """Unserializable, exact active-owner proof for one persistent generation."""
    _owner: object
    _thread: int
    _root: object
    _store: object
    _scope: str
    _closure: object
    _capabilities: object
    _validator: object
    _progress: object
    admission_bytes: int
    before_fence_result: object = None
    _device_read: object = None

    def _active(self):
        owner = self._owner
        if (threading.get_ident() != self._thread or owner._closed or not owner._busy
                or owner.root is not self._root or owner.store is not self._store
                or owner.store.owner_scope != self._scope
                or owner.__dict__.get("_active_save_boundary") is not self):
            raise UltraNativeNeuralStateError("streamed neural save needs its exact active owner/thread boundary")

    def validate(self):
        self._active()
        self._validator()

    def save_streamed(self, revision):
        self._active()
        with self.read_scope():
            return self._owner._save_streamed_in_boundary(revision, self)

    def read_scope(self):
        return nullcontext() if self._device_read is None else self._device_read.validation_window()

    def validation_window(self):
        return nullcontext() if self._device_read is None else self._device_read.hold_validation_window()

    @property
    def saved_pointer(self):
        with self.read_scope(): self.validate()
        pointer = self._progress.get("pointer")
        if (type(pointer) is not StatePointer or not self._progress["committed"]
                or self._progress["writing"] or pointer.owner_scope != self._scope):
            raise UltraNativeNeuralStateError("streamed boundary has no actual just-saved persistent pointer")
        return pointer

    def read_only_state(self, *, revision=0):
        with self.read_scope():
            return self._read_only_state(revision=revision)

    def _read_only_state(self, *, revision=0):
        """Borrow current exact byte streams; no Store write or counter bump.

        The composing reader may supply its already-authenticated saved
        revision for structural comparison. This never makes that number or
        the returned tree ownership authority, and all byte sources expire
        with this exact active boundary.
        """
        self.validate()
        if type(revision) is not int or not 0 <= revision <= _MAX:
            raise UltraNativeNeuralStateError("read-only native state revision is invalid")
        state = self._progress.get("composed_state")
        if state is None:
            state = _stream_capture(self._closure, self._scope, self._capabilities,
                self._store.chunk_bytes, self._progress["partial"], device_read=self._device_read)
        rebind = self._progress.get("stream_rebinder")
        result = rebind(state) if rebind is not None else _stream_paged_leaves(state, self._store.chunk_bytes)
        result["revision"] = revision
        self.validate()
        def checked(value):
            if type(value) is ByteSource:
                def chunks():
                    self._active()
                    for block in value._chunks(self._store.chunk_bytes):
                        self._active(); yield block
                    self._active()
                return ByteSource(value.size, chunks)
            if type(value) is dict: return {key: checked(item) for key, item in value.items()}
            if type(value) is tuple: return tuple(checked(item) for item in value)
            if type(value) is list: return [checked(item) for item in value]
            return value
        return checked(result)


class _StreamedSnapshotRetirement:
    """Release source pins and borrowed arrays even if an expired proof is kept."""
    def __init__(self, partial):
        self.partial, self.snapshot = partial, projection._SnapshotRetirement(partial)
    def close(self):
        self.snapshot.close()
        self.partial.clear()


class _EphemeralRetirement:
    def __init__(self, store): self.store = store
    def close(self): self.store.discard_ephemeral()


class _RecurrentCleanup:
    """Retry a canonical owner's partial read without closing its authority."""
    def __init__(self, owner): self.owner = owner
    def close(self): self.owner.retry_cleanup()


class _DeviceFamilyRetirement:
    def __init__(self, family): self.family = family
    def close(self):
        if self.family is not None:
            self.family.retry_cleanup()
            self.family = None


def _neural_tensor_records(root):
    """Only registered buffers after exact closed-type neural inspection.

    Walk the validated module graph itself, not arbitrary attributes or an
    overridable named_modules implementation. Triggers/derived fixed buffers
    join the raw source fence even when their format intentionally regenerates
    them rather than serializing them as learned authority.
    """
    seen, stack, records = set(), [("", root)], []
    while stack:
        path, module = stack.pop()
        if id(module) in seen: continue
        seen.add(id(module))
        for name, value in module._buffers.items():
            if value is not None:
                if type(value) is not torch.Tensor:
                    raise UltraNativeNeuralStateError("neural retained buffer is not an exact Tensor")
                records.append((("neural", "module", path or "root", "buffer", name), value))
                if len(records) > 4096:
                    raise UltraNativeNeuralStateError("neural Tensor source inventory exceeds its bounded leaf window")
        stack.extend((path + "." + name if path else name, child)
            for name, child in reversed(tuple(module._modules.items())) if child is not None)
    return tuple(records)


def neural_tensor_leaves(root_or_adapter):
    """Callback-free complete addressed source inventory for collective fences."""
    if type(root_or_adapter) is UltraNativeNeuralState:
        root_or_adapter._inspect()
        root = root_or_adapter.root
    else:
        root = root_or_adapter
        _inspect(root)
    return _neural_tensor_records(root)


def _tensor_source_signature(root, device_read=None):
    records = _neural_tensor_records(root)
    if device_read is not None:
        device_read.assert_closure(tuple((path, value) for path, value in records if value.device.type != "cpu"))
    result = []
    for path, value in records:
        storage = value.untyped_storage()
        binding = (id(value), storage._cdata, storage.nbytes(), value.storage_offset(),
            tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device), value._version)
        raw = None
        if value.device.type == "cpu":
            width = value.element_size()
            if storage.nbytes() % width:
                raise UltraNativeNeuralStateError("neural CPU source storage has incomplete element geometry")
            data = value.detach().as_strided((storage.nbytes() // width,), (1,), 0).view(torch.uint8)
            digest = hashlib.sha256()
            for start in range(0, data.numel(), 65536): digest.update(data[start:start + 65536].numpy().tobytes())
            raw = digest.digest()
        elif device_read is not None:
            raw = device_read.digest(value)
        result.append((path, binding, raw))
    return tuple(result)


@contextmanager
def _device_source_family(adapter, records, progress=None):
    gpu = tuple((path, value) for path, value in records if value.device.type != "cpu")
    if not gpu:
        yield None
        return
    from .ultra_device_tensor_state import UltraDeviceTensorFamily
    family = UltraDeviceTensorFamily(adapter.resources, gpu, chunk_bytes=max(64, min(65536, adapter.store.chunk_bytes)))
    try:
        with family: yield family
    except BaseException as error:
        if getattr(error, "retirement_owner", None) is family:
            adapter._retired.append(_Retired(_DeviceFamilyRetirement(family), family, True))
            if progress is not None and progress["committed"]:
                raise UltraNativeNeuralCleanupError(len(adapter._retired), committed=True,
                    owner=adapter, operation_error=error, receipt=progress["receipt"]) from error
        raise


def _domains(root):
    values = tuple(root.__dict__.get("_ultra_native_registry_domains", ()))
    domain = root.__dict__.get(REGISTRY_DOMAIN)
    if domain is not None: values += (domain,)
    from .ultra_native_factory import UltraRegistryDomain
    from .ultra_connected_ownership import UltraCompositeDomain
    actual = {}
    for value in values:
        if type(value) is UltraCompositeDomain:
            actual.update((id(item), item) for item in value.domains)
        elif type(value) is UltraRegistryDomain:
            actual[id(value)] = value
        else:
            raise UltraNativeNeuralStateError("joint neural state has an unsupported actual execution domain")
    return tuple(sorted(actual.values(), key=id))


def _configuration(module):
    if type(module) in auxiliary.TYPES: return auxiliary.configuration(module)
    if type(module) is LIFPopulation:
        return {"type": "LIFPopulation", "neurons": module.neurons, "leak": module.leak, "threshold": module.threshold}
    return {"type": "AssociativeSpikingRouter", "ideaDim": module.idea_dim, "neurons": module.neurons}


def _cortical_configuration(region):
    return {"ownerId": region.owner_id, "width": region.width, "bestPickEnabled": region.best_pick_enabled,
        "coordinationEnabled": region.coordination_enabled, "coordinationWorkers": region.coordination_workers,
        "controlOwner": region.control_owner.owner_id,
        "projections": tuple((source, target, region.projections[source + "_" + target].owner.owner_id)
            for source in CORTICAL_ROLES for target in CORTICAL_ROLES)}


def _activity_fields(module):
    if type(module) in auxiliary.TYPES: return auxiliary.fields(module)
    return _LIF_FIELDS if type(module) is LIFPopulation else _ROUTER_FIELDS


def _validate_activity(module, *, values=False):
    if type(module) in auxiliary.TYPES:
        auxiliary.validate(module, values=values)
        return
    if type(module) not in (LIFPopulation, AssociativeSpikingRouter):
        raise UltraNativeNeuralStateError("unmapped native activity type")
    if (not isinstance(module.__dict__.get(_ACTIVITY_KEY), str) or not module.__dict__[_ACTIVITY_KEY]
            or _ACTIVITY_LOCK not in module.__dict__):
        raise UltraNativeNeuralStateError("native activity needs its explicit Ultra constructor lock")
    fields = _activity_fields(module)
    if set(module._buffers) != set(fields) or module._non_persistent_buffers_set:
        raise UltraNativeNeuralStateError("native activity buffer closure differs from its exact protocol")
    for name, (dtype, shape) in fields.items():
        value = module._buffers[name]
        expected = torch.float32 if dtype == "float32" else torch.long
        if (type(value) is not torch.Tensor or value.dtype != expected or value.layout != torch.strided
                or value.requires_grad or value.grad_fn is not None or not value.is_contiguous()
                or value.storage_offset() != 0 or value.untyped_storage().nbytes() != value.numel() * value.element_size()):
            raise UltraNativeNeuralStateError("native activity is not an exact independent retained buffer")
        if shape is not None and tuple(value.shape) != shape:
            raise UltraNativeNeuralStateError("native activity scalar geometry differs")
        if type(module) is LIFPopulation:
            if tuple(value.shape) != (module.neurons,):
                raise UltraNativeNeuralStateError("retained LIF activity has invalid geometry")
            if values:
                for start in range(0, value.numel(), 4096):
                    part = value[start:start + 4096]
                    if not bool(torch.isfinite(part).all()): raise UltraNativeNeuralStateError("retained LIF activity is nonfinite")
                    if name == "spike_count" and bool((part < 0).any()):
                        raise UltraNativeNeuralStateError("retained LIF spike counts cannot be negative")
        elif name == "active_prefix_neurons":
            if values and not 1 <= int(value) <= module.neurons:
                raise UltraNativeNeuralStateError("retained router active-prefix is invalid")
        else:
            if value.ndim != 1 or not 1 <= value.numel() <= module.neurons:
                raise UltraNativeNeuralStateError("retained router region geometry is invalid")
            if values:
                if int(value[0]) < 1 or int(value[-1]) != module.neurons:
                    raise UltraNativeNeuralStateError("retained router region boundaries are invalid")
                for start in range(1, value.numel(), 4096):
                    stop = min(value.numel(), start + 4096)
                    if bool((value[start:stop] <= value[start - 1:stop - 1]).any()):
                        raise UltraNativeNeuralStateError("retained router regions are not strictly ordered")
    if type(module) is LIFPopulation:
        if (type(module.neurons) is not int or module.neurons < 1 or not 0 <= module.leak < 1
                or not math.isfinite(module.threshold) or module.threshold <= 0):
            raise UltraNativeNeuralStateError("retained LIF configuration is invalid")
    elif (type(module.synapses) is not UltraSTDPSynapses or type(module.population) is not LIFPopulation
            or module.synapses.pre_neurons != module.neurons or module.synapses.post_neurons != module.neurons
            or module.population.neurons != module.neurons):
        raise UltraNativeNeuralStateError("native router learned/activity geometry is not one exact Ultra closure")


def _nap_configuration(module):
    from .nap_memory import NapMemoryLevel
    if type(module) is not NapMemoryLevel:
        raise UltraNativeNeuralStateError("native Nap view has a foreign receiving-memory implementation")
    module._check_layout()
    values = (module.width, module.rank, module.interval, module.observed_tokens,
        module.last_update_tokens, module.reset_count)
    if (any(type(value) is not int or not 0 <= value <= (1 << 53) - 1 for value in values)
            or not 1 <= module.rank <= module.width or module.interval < 1
            or module.last_update_tokens > module.observed_tokens):
        raise UltraNativeNeuralStateError("native Nap view has invalid actual geometry/cadence")
    return {"width": module.width, "rank": module.rank, "updateInterval": module.interval,
        "activeExperts": module.active_indices(), "observedTokens": module.observed_tokens,
        "lastUpdateTokens": module.last_update_tokens, "resetCount": module.reset_count,
        **({"temporaryExperts": module.temporary_indices()} if module.temporary_indices() else {})}


def _inspect(root, *, max_nodes=100000, metadata_budget=131072, allow_activity_only=False):
    if not isinstance(root, nn.Module): raise TypeError("joint neural state requires an actual module root")
    from .ultra_connected_ownership import composite_domain, stable_identity, COMPOSITE_ATTRIBUTE
    ownership = composite_domain(root)
    domains = _domains(root)
    with ExitStack() as scopes:
        for domain in domains: scopes.enter_context(domain.registry_read())
        nodes, first, visiting, edges, paths, views, nap_levels = {}, {}, set(), [], {}, [], {}
        count, estimate = 0, 4096
        def visit(module, path):
            nonlocal count, estimate
            count += 1; estimate += 512 + len(path.encode("utf-8")) * 8
            if count > max_nodes or estimate > metadata_budget * 32:
                raise UltraNativeNeuralStateError("joint alias closure exceeds bounded metadata")
            if not isinstance(module, nn.Module) or id(module) in visiting:
                raise UltraNativeNeuralStateError("joint module closure is invalid or cyclic")
            identity = id(module)
            if any(name in module.__dict__ for name in _UNSUPPORTED_REGISTRIES) or any(
                    module.__dict__.get(name, False) for name in _UNSUPPORTED_MARKERS):
                raise UltraNativeNeuralStateError("substrate learned owners need their own joined state protocol")
            alias = first.setdefault(identity, path)
            paths.setdefault(identity, []).append(path)
            nodes[identity] = module
            children = tuple((name, child) for name, child in module._modules.items() if child is not None)
            edges.append((path, identity, tuple((name, id(child)) for name, child in children)))
            if any(parameter is not None for parameter in module._parameters.values()):
                raise UltraNativeNeuralStateError("floating learned Parameters are not a closed Ultra joint state")
            if type(module) is UltraTorchMatrixOwner:
                if set(module._buffers) != {"_autograd_trigger"}:
                    raise UltraNativeNeuralStateError("projection owner contains unmapped auxiliary buffers")
            elif type(module) is UltraSTDPSynapses:
                if module._modules or set(module._buffers) != {"pre_trace", "post_trace", "plasticity_events", "decay_cycles"}:
                    raise UltraNativeNeuralStateError("recurrent learned owner contains unmapped children or activity")
            elif type(module) is UltraCorticalControlOwner:
                if module._modules or set(module._buffers) != {"_autograd_trigger"}:
                    raise UltraNativeNeuralStateError("cortical learned controls have unmapped auxiliary state")
            elif type(module) is UltraTorchCorticalRegion:
                if module._buffers or module._closed or module._closing:
                    raise UltraNativeNeuralStateError("cortical learned view is closed or contains unmapped auxiliary state")
                views.append({"path": path, "aliasOf": alias, "type": type(module).__name__,
                    "configuration": _cortical_configuration(module)})
            elif type(module) in projection._VIEW_TYPES:
                if any(value is not None for value in module._buffers.values()):
                    raise UltraNativeNeuralStateError("projection view contains unmapped auxiliary state")
                views.append({"path": path, "aliasOf": alias, "type": type(module).__name__, "configuration": module.get_extra_state()})
            elif type(module) in (LIFPopulation, AssociativeSpikingRouter, *auxiliary.TYPES): _validate_activity(module)
            elif ownership is not None and type(module) in (auxiliary.connected.ConnectedOmniDecoder, auxiliary.connected.RegionExchange):
                if module._buffers:
                    raise UltraNativeNeuralStateError("connected topology view contains undeclared retained buffers")
                views.append({"path": path, "aliasOf": alias, "type": type(module).__name__,
                    "configuration": ownership.view_configuration(module)})
            elif type(module) is auxiliary.native.RotaryEmbedding:
                views.append({"path": path, "aliasOf": alias, "type": type(module).__name__,
                    "configuration": auxiliary.rope_configuration(module)})
            elif type(module).__name__ == "NapMemoryLevel" and type(module).__module__ == __package__ + ".nap_memory":
                if module._buffers:
                    raise UltraNativeNeuralStateError("native Nap view contains undeclared retained buffers")
                views.append({"path": path, "aliasOf": alias, "type": "NapMemoryLevel",
                    "configuration": _nap_configuration(module)})
                nap_levels[id(module)] = module
            elif (isinstance(module, (UltraTorchMatrixOwner, UltraSTDPSynapses, LIFPopulation, AssociativeSpikingRouter,
                                      UltraCorticalControlOwner, UltraTorchCorticalRegion))
                    or isinstance(module, (*auxiliary.TYPES, auxiliary.native.RotaryEmbedding))
                    or getattr(module, "_ultra_cortical_authority", False)
                    or isinstance(module, projection._VIEW_TYPES)):
                raise UltraNativeNeuralStateError("learned/activity subclasses need their own explicit joint protocol")
            elif (getattr(module, "ternary_eligible", False) or getattr(module, "packed_synapse_container", False)
                    or callable(getattr(module, "authoritative_packed_tensors", None))
                    or any(value is not None for value in module._buffers.values())):
                raise UltraNativeNeuralStateError("legacy learned or unknown persistent auxiliary state is not a joint checkpoint")
            visiting.add(identity)
            for name, child in children: visit(child, path + "." + name if path else name)
            visiting.remove(identity)
        visit(root, "")
        projections = tuple(sorted((node for node in nodes.values() if type(node) is UltraTorchMatrixOwner), key=lambda owner: owner.owner_id))
        recurrences = tuple(sorted((node for node in nodes.values() if type(node) is UltraSTDPSynapses), key=lambda owner: owner.owner_id))
        cortical = tuple(sorted((node for node in nodes.values() if type(node) is UltraCorticalControlOwner), key=lambda owner: owner.owner_id))
        regions = tuple(node for node in nodes.values() if type(node) is UltraTorchCorticalRegion)
        for module, controls in cortical_plan(root, regions):
            registered = module.__dict__.get(CORTICAL_REGISTRY, ())
            if ((controls and (type(registered) is not tuple or registered != controls)) or
                    (not controls and CORTICAL_REGISTRY in module.__dict__)):
                raise UltraNativeNeuralStateError("cortical learned registry is missing, malformed or stale")
        activity = tuple(sorted((node for node in nodes.values() if type(node) in (LIFPopulation, AssociativeSpikingRouter, *auxiliary.TYPES)),
            key=lambda module: module.__dict__[_ACTIVITY_KEY]))
        if not projections and not recurrences and not cortical and not allow_activity_only:
            raise UltraNativeNeuralStateError("joint state needs an explicit learned Ultra owner closure")
        for name, actual in ((OWNER_REGISTRY, projections), (RECURRENCE_REGISTRY, recurrences), (CORTICAL_REGISTRY, cortical)):
            registered = root.__dict__.get(name, ())
            if (type(registered) is not tuple or len(registered) != len(actual)
                    or {id(item) for item in registered} != {id(item) for item in actual}):
                raise UltraNativeNeuralStateError("joint state has a missing, foreign or stale learned-owner registry")
        identities = [stable_identity(ownership, owner) for owner in (*projections, *recurrences, *cortical)] + [
            node.__dict__[_ACTIVITY_KEY] if ownership is None else ownership.activity_address(node) for node in activity]
        if len(set(identities)) != len(identities): raise UltraNativeNeuralStateError("joint stable owner identities collide")
        storages = set()
        for module in activity:
            for tensor in module._buffers.values():
                storage = str(tensor.device), tensor.untyped_storage()._cdata
                if storage in storages: raise UltraNativeNeuralStateError("unmapped auxiliary storage aliases are not independent typed activity")
                storages.add(storage)
        # Generic containers may hold scalar/configuration metadata, but not a
        # hidden unregistered tensor master or an unregistered module alias.
        checked = set()
        def metadata(value):
            nonlocal estimate
            if id(value) in checked: return
            checked.add(id(value)); estimate += sys.getsizeof(value)
            if estimate > metadata_budget * 32: raise UltraNativeNeuralStateError("joint hidden metadata exceeds admission envelope")
            if isinstance(value, torch.Tensor): raise UltraNativeNeuralStateError("unregistered tensor state is not a closed joint checkpoint")
            attributes = getattr(value, "__dict__", {})
            if any(attributes.get(name, False) for name in _UNSUPPORTED_MARKERS):
                raise UltraNativeNeuralStateError("plain substrate learned state cannot be omitted by joint rollback")
            if isinstance(value, nn.Module):
                if id(value) not in nodes: raise UltraNativeNeuralStateError("unregistered module state is not a closed joint checkpoint")
                return
            if type(value) is dict:
                for key, item in value.items(): metadata(key); metadata(item)
            elif type(value) in (tuple, list, set, frozenset):
                for item in value: metadata(item)
        ignored = {"_modules", "_parameters", "_buffers", OWNER_REGISTRY, RECURRENCE_REGISTRY, CORTICAL_REGISTRY, REGISTRY_DOMAIN,
                   "_ultra_native_registry_domains", COMPOSITE_ATTRIBUTE, _ACTIVITY_LOCK, _FENCE}
        for node in nodes.values():
            if type(node) in (UltraTorchMatrixOwner, UltraSTDPSynapses, UltraCorticalControlOwner): continue
            for name, value in node.__dict__.items():
                if name not in ignored and not auxiliary.derived_metadata(node, name, value): metadata(value)
        return _Closure(projections, recurrences, activity,
            tuple(tuple(paths[id(owner)]) for owner in projections), tuple(tuple(paths[id(owner)]) for owner in recurrences),
            tuple(tuple(paths[id(module)]) for module in activity), tuple(_configuration(module) for module in activity),
            tuple(views), tuple(edges), domains, cortical, tuple(tuple(paths[id(owner)]) for owner in cortical), ownership,
            tuple(nap_levels.values()))


def _lock_entries(closure):
    result = [("learned:" + owner.owner_id, id(owner), owner._lock) for owner in (*closure.projections, *closure.recurrences)]
    result += [("activity:" + node.__dict__[_ACTIVITY_KEY], id(node), node.__dict__[_ACTIVITY_LOCK]) for node in closure.activity]
    result += [("z-control:" + owner.owner_id, id(owner), owner._lock) for owner in closure.cortical]
    return tuple(sorted(result, key=lambda value: value[:2]))


@contextmanager
def _locked(closure):
    with ExitStack() as stack:
        for _key, _identity, lock in _lock_entries(closure): stack.enter_context(lock)
        for domain in closure.domains: stack.enter_context(domain.registry_read())
        yield


@contextmanager
def _execution(closure, kind, receipts=None):
    """Execution before any owner/activity locks; no lock-order upgrade."""
    with ExitStack() as scopes:
        for domain in closure.domains:
            if receipts is not None:
                receipt = receipts.get(id(domain))
                domain._execution_gate.validate_receipt(receipt, kind)
            else:
                scopes.enter_context(domain._execution_gate.exclusive(kind))
        yield


@contextmanager
def _learning_execution(closure, receipts):
    """No gate upgrade: require the exact actual writer already held by host."""
    if type(receipts) is dict:
        if set(receipts) != {id(domain) for domain in closure.domains}:
            raise UltraNativeNeuralStateError("joint learning receipt dictionary has foreign or missing domain IDs")
        receipts = tuple((domain, receipts[id(domain)]) for domain in closure.domains)
    if (type(receipts) is not tuple or not closure.domains or len(receipts) != len(closure.domains)
            or any(type(item) is not tuple or len(item) != 2 for item in receipts)):
        raise UltraNativeNeuralStateError("joint learning snapshot needs exact active domain writer receipts")
    values = {id(domain): (domain, receipt) for domain, receipt in receipts}
    if len(values) != len(receipts) or set(values) != {id(domain) for domain in closure.domains}:
        raise UltraNativeNeuralStateError("joint learning snapshot has foreign, duplicate or missing writer domains")
    def validate():
        for domain in closure.domains:
            declared, receipt = values[id(domain)]
            if declared is not domain: raise UltraNativeNeuralStateError("joint learning writer belongs to another domain")
            domain._execution_gate.validate_receipt(receipt, "learning")
    validate()
    try: yield validate
    finally: validate()


def _available(closure):
    for owner in closure.projections: projection._available(owner)
    for owner in closure.recurrences:
        if owner._closed or owner._busy or owner._retired or (owner.pool is not None and owner.pool.pending_retirements):
            raise UltraNativeNeuralStateError("joint recurrent owner is active, closed or awaiting cleanup")
    for owner in closure.cortical:
        if owner._closed or owner._mutation_phase is not None or owner._active_wave is not None or owner._readers or owner._retired:
            raise UltraNativeNeuralStateError("joint cortical learned controls are active, closed or awaiting cleanup")
    for module in closure.activity:
        if module.__dict__.get(_FENCE) is not None:
            raise UltraNativeNeuralStateError("joint activity is already fenced")
        _validate_activity(module)


def _projection_signature(owner):
    result = (owner.generation_signature(), owner._pending_stability_events, id(owner._eligibility), id(owner._bias_eligibility),
        id(owner._row_stability), id(owner._bias_row_stability), id(owner._resident_lease))
    if owner._paged_activity_state:
        result += (id(owner.paged_state_pool), owner._activity_dirty_page_limit, tuple(sorted(owner._credit_binding.items())),
            None if owner._bias_credit_binding is None else tuple(sorted(owner._bias_credit_binding.items())))
    return result


def _signature(closure):
    value = (tuple(_projection_signature(owner) for owner in closure.projections),
        tuple(owner.generation_signature() for owner in closure.recurrences),
        tuple((id(node._buffers), tuple((name, id(value), value._version, tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device))
            for name, value in node._buffers.items()), _configuration(node)) for node in closure.activity),
        tuple(_cortical_signature(owner) for owner in closure.cortical))
    return value if not closure.nap_levels else (*value, tuple((id(level), _nap_configuration(level)) for level in closure.nap_levels))


def _cortical_signature(owner):
    digest = hashlib.sha256()
    for field in (owner.codes, owner.remainders):
        for role in CORTICAL_ROLES:
            for name in CONTROL_NAMES:
                data = memoryview(field[role][name]).cast("B")
                for start in range(0, len(data), 4096): digest.update(data[start:start + 4096])
    return owner.generation_signature(), owner.learning_rate, id(owner._resident_lease), digest.digest()


@contextmanager
def _fenced(closure):
    """Caller holds the complete sorted lock/domain set before entering."""
    _available(closure)
    capabilities = {}
    with ExitStack() as stack:
        for owner in closure.projections:
            capabilities[id(owner)] = stack.enter_context(owner._mutation("joint-neural-state"))
        for owner in closure.cortical:
            capabilities[id(owner)] = stack.enter_context(owner._learned_phase())
        for owner in closure.recurrences:
            capabilities[id(owner)] = stack.enter_context(owner._learned_phase())
        marker = object()
        for module in closure.activity: module.__dict__[_FENCE] = marker
        try: yield capabilities
        finally:
            for module in closure.activity: module.__dict__.pop(_FENCE, None)


@contextmanager
def _learning_recovery_fenced(closure):
    """Idle authorities may retain old cleanup queues; never swap those away."""
    for owner in closure.projections:
        owner._open()
        if owner._mutation_phase is not None or getattr(owner, "_ultra_native_deferred_step", None) is not None:
            raise UltraNativeNeuralStateError("learning recovery requires derivative consumers to unwind first")
    for owner in closure.recurrences:
        if owner._closed or owner._busy: raise UltraNativeNeuralStateError("learning recovery recurrent owner is still active")
    for owner in closure.cortical:
        if owner._closed or owner._mutation_phase is not None or owner._active_wave is not None or owner._readers:
            raise UltraNativeNeuralStateError("learning recovery requires cortical waves/readers to unwind first")
    if any(module.__dict__.get(_FENCE) is not None for module in closure.activity):
        raise UltraNativeNeuralStateError("learning recovery native activity is still active")
    with ExitStack() as stack:
        for owner in closure.projections:
            stack.enter_context(owner._mutation("prepaid-joint-learning-recovery", allow_pending=True))
        for owner in closure.cortical:
            stack.enter_context(owner._phase("prepaid-joint-learning-recovery", allow_pending=True))
        for owner in closure.recurrences: owner._busy = True
        marker = object()
        for module in closure.activity: module.__dict__[_FENCE] = marker
        try: yield
        finally:
            for module in closure.activity: module.__dict__.pop(_FENCE, None)
            for owner in closure.recurrences: owner._busy = False


@contextmanager
def activity_boundary(module):
    """Trusted native method guard, activated only by a fresh Ultra constructor."""
    closure = _inspect(module, allow_activity_only=True)
    with ExitStack() as execution:
        for domain in closure.domains:
            execution.enter_context(domain.execution_read(kind="native-activity"))
        with _locked(closure):
            if any(node.__dict__.get(_FENCE) is not None for node in closure.activity):
                raise RuntimeError("native Ultra activity cannot reenter a joint checkpoint callback")
            yield


_INTEGER_ARRAY = array
_INTEGER_TRACE, _INTEGER_PROFILE = sys.gettrace, sys.getprofile
_integer_trace, _integer_profile = partial(_INTEGER_TRACE), partial(_INTEGER_PROFILE)
_INTEGER_NUMPY = sys.modules.get("numpy")
_INTEGER_NDARRAY = getattr(_INTEGER_NUMPY, "ndarray", None)
_INTEGER_RUNTIME = (sys.platform == "darwin" and sys.implementation.name == "cpython"
    and sys.version_info[:2] == (3, 11) and torch.version.git_version == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
    and getattr(_INTEGER_NUMPY, "__version__", None) == "2.2.6"
    and type(_INTEGER_TRACE) is type(len) and _INTEGER_TRACE.__self__ is sys
    and type(_INTEGER_PROFILE) is type(len) and _INTEGER_PROFILE.__self__ is sys)
_INTEGER_TENSOR_METHODS = tuple((name, getattr(torch.Tensor, name, None)) for name in (
    "numpy", "clone", "__iter__", "__int__", "is_contiguous", "is_conj", "is_neg", "_is_zerotensor", "untyped_storage"))
_INTEGER_ITER = torch.Tensor.__iter__
_INTEGER_ITER_CODE = getattr(_INTEGER_ITER, "__code__", None)
_INTEGER_STACK = tuple((name, getattr(torch._C, name, None)) for name in (
    "_len_torch_dispatch_stack", "_len_torch_function_stack", "_are_functorch_transforms_active"))
_INTEGER_MODE_MODULE = sys.modules.get("torch.utils._python_dispatch")
_INTEGER_MODE_CHECK = getattr(_INTEGER_MODE_MODULE, "is_in_torch_dispatch_mode", None)
_INTEGER_MODE_CODE = getattr(_INTEGER_MODE_CHECK, "__code__", None)
_INTEGER_OPS = sys.modules.get("torch._ops")
_INTEGER_PRE_STACK = getattr(_INTEGER_OPS, "_len_torch_dispatch_stack_pre_dispatch", None)
_INTEGER_PRE_CODE = getattr(_INTEGER_PRE_STACK, "__code__", None)
_INTEGER_DISPATCH = getattr(torch._C, "_dispatch_dump_table", None)


def _integer_state_bytes(value, part, code):
    """Same immutable serialization; never seal a live resizable storage."""
    if (array is not _INTEGER_ARRAY or sys.byteorder != "little" or getattr(sys, "monitoring", None) is not None
            or _INTEGER_NDARRAY is None or sys.modules.get("numpy") is not _INTEGER_NUMPY
            or _INTEGER_NUMPY.ndarray is not _INTEGER_NDARRAY
            or any(fn is None or getattr(torch._C, name, None) is not fn or fn() for name, fn in _INTEGER_STACK)
            or _INTEGER_MODE_CODE is None or sys.modules.get("torch.utils._python_dispatch") is not _INTEGER_MODE_MODULE
            or _INTEGER_MODE_MODULE.is_in_torch_dispatch_mode is not _INTEGER_MODE_CHECK
            or not any(ref is _INTEGER_MODE_CODE for ref in get_referents(_INTEGER_MODE_CHECK))
            or _INTEGER_MODE_CHECK(include_infra_modes=True)
            or _INTEGER_PRE_CODE is None or sys.modules.get("torch._ops") is not _INTEGER_OPS
            or _INTEGER_OPS._len_torch_dispatch_stack_pre_dispatch is not _INTEGER_PRE_STACK
            or not any(ref is _INTEGER_PRE_CODE for ref in get_referents(_INTEGER_PRE_STACK)) or _INTEGER_PRE_STACK()
            or any(fn is None or getattr(torch.Tensor, name, None) is not fn for name, fn in _INTEGER_TENSOR_METHODS)
            or _INTEGER_ITER_CODE is None or not any(ref is _INTEGER_ITER_CODE for ref in get_referents(_INTEGER_ITER))):
        return None
    dtype, width = (torch.uint8, 1) if code == "B" else (torch.int64, 8)
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype is not dtype
            or not value.is_contiguous() or type(part) is not torch.Tensor or part.device.type != "cpu"
            or part.dtype is not dtype or part.layout != torch.strided or part.ndim != 1 or not part.is_contiguous()
            or part.is_conj() or part.is_neg() or part._is_zerotensor() or part.numel() < 4096
            or _INTEGER_ARRAY(code).itemsize != width):
        return None
    storage = part.untyped_storage()
    offset, size = part.storage_offset() * width, part.numel() * width
    if offset < 0 or offset + size > storage.nbytes(): return None
    if storage.resizable():
        # The old array -> bytes path already owns one full value buffer
        # plus its immutable image. Clone before NumPy seals the buffer.
        if _INTEGER_DISPATCH is None or torch._C._dispatch_dump_table is not _INTEGER_DISPATCH:
            return None
        for operation, line_number in (("aten::clone", "12612"), ("aten::copy_", "3332")):
            suffix = "/RegisterCompositeExplicitAutograd_0.cpp:" + line_number + " [default backend kernel]"
            if not any(line.startswith("CPU: registered at ") and line.endswith(suffix)
                    for line in _INTEGER_DISPATCH(operation).splitlines()):
                return None
        copied = part.clone(memory_format=torch.contiguous_format)
        if (type(copied) is not torch.Tensor or copied.device.type != "cpu" or copied.dtype is not dtype
                or copied.shape != part.shape or copied.untyped_storage()._cdata == storage._cdata):
            return None  # Never let a substituted clone seal the original.
        part = copied
    host_array = part.numpy()
    if type(host_array) is not _INTEGER_NDARRAY or host_array.nbytes != size:
        return None
    return host_array.tobytes()


def _tensor_state(value):
    dtype, code = _tensor_type(value)
    part = value.detach().cpu().reshape(-1)
    raw = None
    if (_INTEGER_RUNTIME and code in ("q", "B") and sys.gettrace is _INTEGER_TRACE and sys.getprofile is _INTEGER_PROFILE
            and _integer_trace() is None and _integer_profile() is None):
        raw = _integer_state_bytes(value, part, code)
    if raw is None:
        data = array(code, (float(item) if code == "f" else int(item) for item in part))
        if data.itemsize != value.element_size(): raise UltraNativeNeuralStateError("host activity integer/float width is unsupported")
        if sys.byteorder != "little": data.byteswap()
        raw = data.tobytes()
    return {"dtype": dtype, "shape": tuple(value.shape), "endianness": "little", "data": raw}


def _tensor_type(value):
    result = {torch.float32: ("float32", "f"), torch.long: ("int64", "q"), torch.uint8: ("uint8", "B")}
    if value.dtype not in result: raise UltraNativeNeuralStateError("native activity has an unsupported tensor type")
    return result[value.dtype]


def _restore_tensor(value, canonical, *, dynamic=False):
    dtype, code = _tensor_type(canonical)
    if (type(value) is not dict or set(value) != {"dtype", "shape", "endianness", "data"}
            or value["dtype"] != dtype or value["endianness"] != "little"
            or type(value["shape"]) is not tuple or len(value["shape"]) > 2
            or any(type(dimension) is not int or not 0 <= dimension <= _MAX for dimension in value["shape"])
            or (not dynamic and value["shape"] != tuple(canonical.shape))):
        raise UltraNativeNeuralStateError("typed native activity schema/geometry differs")
    raw = value["data"]
    if type(raw) is VerifiedBlob: raw = raw.materialize()
    if type(raw) is not bytes or len(raw) != math.prod(value["shape"]) * canonical.element_size():
        raise UltraNativeNeuralStateError("typed native activity byte inventory is incomplete")
    data = array(code); data.frombytes(raw)
    if sys.byteorder != "little": data.byteswap()
    if not data:
        return torch.empty(value["shape"], dtype=canonical.dtype, device=canonical.device)
    return torch.frombuffer(data, dtype=canonical.dtype).clone().reshape(value["shape"]).to(canonical.device)


def _resident_parts(state, closure):
    result = [entry["state"] for entry, owner in zip(state["projections"], closure.projections) if not owner._paged_activity_state]
    result.extend(entry["state"] if owner.pool is None else
        {name: entry["state"][name] for name in ("preTrace", "postTrace")}
        for entry, owner in zip(state["recurrences"], closure.recurrences))
    result.append(state["activity"])
    result.append(state["cortical"])
    return tuple(result)


def _capture(closure, scope, revision, capabilities, partial, *, device_read=None):
    if device_read is not None:
        # This is checkpoint DATA readback, not CPU execution of the model.
        # The real addressed GPU family streams exact bytes through its
        # already-admitted <=64KiB native read workspace.
        streamed=_stream_capture(closure,scope,capabilities,65536,partial,device_read)
        result=_materialize_snapshot_stream(streamed)
        result["revision"]=revision
        return result
    state = {"format": FORMAT, **closure.snapshot_header(), "ownerScope": scope, "revision": revision,
        "projections": [], "recurrences": [], "cortical": [], "activity": [], "views": closure.views}
    partial.append(state)
    from .ultra_torch_paged_state import snapshot as paged_snapshot
    for owner, paths in zip(closure.projections, closure.projection_paths):
        value = paged_snapshot(owner, capability=capabilities[id(owner)]) if owner._paged_activity_state else owner.get_extra_state()
        state["projections"].append({"ownerId": closure.owner_key(owner), "paths": paths, "state": value})
    for owner, paths in zip(closure.recurrences, closure.recurrence_paths):
        entry = {"ownerId": closure.owner_key(owner), "paths": paths, "state": None}
        state["recurrences"].append(entry)
        entry["state"] = owner._snapshot()
    for owner, paths in zip(closure.cortical, closure.cortical_paths):
        state["cortical"].append({"ownerId": closure.owner_key(owner), "paths": paths, "state": owner.get_extra_state()})
    for module, paths, configuration in zip(closure.activity, closure.activity_paths, closure.activity_configuration):
        state["activity"].append({"ownerId": closure.activity_key(module), "paths": paths,
            "configuration": configuration, "buffers": {name: _tensor_state(value) for name, value in module._buffers.items()}})
    for name in ("projections", "recurrences", "cortical", "activity"): state[name] = tuple(state[name])
    return state


def _materialize_snapshot_stream(value):
    """Only trusted byte-source leaves of the prepaid RAM beforeimage."""
    kind=type(value)
    if kind is ByteSource:
        data=bytearray(value.size);offset=0
        for block in value._chunks(65536):
            data[offset:offset+len(block)]=block;offset+=len(block)
        if offset!=value.size:raise UltraNativeNeuralStateError("native RAM snapshot lost exact source bytes")
        return bytes(data)
    if kind is dict:return {key:_materialize_snapshot_stream(item)for key,item in value.items()}
    if kind in(tuple,list):
        items=[_materialize_snapshot_stream(item)for item in value]
        return tuple(items)if kind is tuple else items
    return value  # Existing actual paged-snapshot/read-pin leaves keep their original custody.


def _validate_snapshot(value, closure, scope, revision):
    header = closure.snapshot_header()
    fields = _FIELDS | ({"connectedOwnership"} if closure.ownership is not None else set())
    if (type(value) is not dict or set(value) != fields or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] != header["version"] or value["ownerScope"] != scope
            or (closure.ownership is not None and value["connectedOwnership"] != header["connectedOwnership"])
            or type(value["revision"]) is not int or value["revision"] != revision or value["views"] != closure.views):
        raise UltraNativeNeuralStateError("joint snapshot format, scope, revision or view configuration differs")
    for name, owners, paths in (("projections", closure.projections, closure.projection_paths),
                                ("recurrences", closure.recurrences, closure.recurrence_paths),
                                ("cortical", closure.cortical, closure.cortical_paths)):
        if type(value[name]) is not tuple or len(value[name]) != len(owners):
            raise UltraNativeNeuralStateError("joint snapshot has missing or extra learned owners")
        for entry, owner, aliases in zip(value[name], owners, paths):
            if type(entry) is not dict or set(entry) != _ENTRY or entry["ownerId"] != closure.owner_key(owner) or entry["paths"] != aliases:
                raise UltraNativeNeuralStateError("joint snapshot learned owner IDs or alias paths differ")
    if type(value["activity"]) is not tuple or len(value["activity"]) != len(closure.activity):
        raise UltraNativeNeuralStateError("joint snapshot is missing native retained activity")
    for entry, module, paths, configuration in zip(value["activity"], closure.activity, closure.activity_paths, closure.activity_configuration):
        if (type(entry) is not dict or set(entry) != {"ownerId", "paths", "configuration", "buffers"}
                or entry["ownerId"] != closure.activity_key(module) or entry["paths"] != paths
                or entry["configuration"] != configuration or type(entry["buffers"]) is not dict
                or set(entry["buffers"]) != set(module._buffers)):
            raise UltraNativeNeuralStateError("joint native activity type, IDs, aliases or fields differ")


def _prepare(closure, state, staged_projections, staged_recurrences, staged_cortical=None, *, _composite_source=None):
    if closure.cortical and staged_cortical is None:
        raise UltraNativeNeuralStateError("joint restore must own every staged cortical learned control")
    cache = {}
    entries = tuple({**entry, "state": entry["state"] if owner._paged_activity_state else projection._materialize(entry["state"], cache)}
        for entry, owner in zip(state["projections"], closure.projections))
    projection._prepare_projection_restore(closure.projections, entries, staged_projections, _composite_source=_composite_source)
    for canonical, entry in zip(closure.recurrences, state["recurrences"]):
        candidate = UltraSTDPSynapses.__new__(UltraSTDPSynapses)
        staged_recurrences.append(candidate)
        UltraSTDPSynapses.__init__(candidate, canonical.pre_neurons, canonical.post_neurons, owner_id=canonical.owner_id,
            resources=canonical.resources, pool=canonical.pool, tile_bytes=canonical.tile_bytes, dirty_page_limit=canonical.dirty_page_limit)
        value = entry["state"] if canonical.pool is not None else projection._materialize(entry["state"], cache)
        grant = None if _composite_source is None or canonical.pool is None else _composite_source.grant(canonical, candidate, value)
        candidate.restore(value, _restore_source=grant)
    for canonical, entry in zip(closure.cortical, state["cortical"]):
        value = projection._materialize(entry["state"], cache)
        canonical._validated(value)
        candidate = UltraCorticalControlOwner.__new__(UltraCorticalControlOwner)
        staged_cortical.append(candidate)
        UltraCorticalControlOwner.__init__(candidate, canonical.owner_id, canonical.width,
            resources=canonical.resources, seed=canonical.seed, learning_rate=canonical.learning_rate)
        candidate.set_extra_state(value)
    activity = []
    for module, entry in zip(closure.activity, state["activity"]):
        buffers = {name: _restore_tensor(value, module._buffers[name], dynamic=type(module) in auxiliary.TYPES)
            for name, value in entry["buffers"].items()}
        # Validate with a constructor-free exact component, never a new model.
        fixture = type(module).__new__(type(module)); fixture.__dict__.update(module.__dict__)
        fixture.__dict__["_buffers"] = buffers
        _validate_activity(fixture, values=True)
        activity.append(buffers)
    return tuple(activity)


@dataclass
class _JointPublication:
    prepared: tuple
    activity: tuple

    def apply(self):
        """Existing dictionary slots only; caller owns the collective fence."""
        for target, retiree, fields, epoch, old, new in self.prepared:
            for name, value in zip(fields, new): target[name] = value
            target["_epoch"] = epoch + 1
            for name, value in zip(fields, old): retiree[name] = value
        for target, _old, new in self.activity: target["_buffers"] = new

    def rollback(self):
        for target, retiree, fields, epoch, old, new in self.prepared:
            for name, value in zip(fields, old): target[name] = value
            target["_epoch"] = epoch
            for name, value in zip(fields, new): retiree[name] = value
        for target, old, _new in self.activity: target["_buffers"] = old

    @property
    def retired_activity(self): return tuple(old for _target, old, _new in self.activity)


def _publication_plan(closure, projections, recurrences, activity, cortical=()):
    """Closed typed plan for joint neural and later typed host-control commits."""
    if len(cortical) != len(closure.cortical):
        raise UltraNativeNeuralStateError("joint publication cannot omit cortical learned controls")
    if any(owner._epoch >= _MAX for owner in (*closure.projections, *closure.recurrences, *closure.cortical)):
        raise UltraNativeNeuralStateError("joint restoration epoch exhausted")
    changes = []
    for canonical, candidate in zip(closure.projections, projections):
        fields = projection._SWAP_FIELDS
        if canonical._paged_activity_state:
            if candidate.paged_state_pool is not canonical.paged_state_pool:
                raise UltraNativeNeuralStateError("joint projection restoration changed the authorized pool")
            fields += ("_credit_binding", "_bias_credit_binding", "_activity_dirty_page_limit")
        changes.append((canonical.__dict__, candidate.__dict__, fields, canonical._epoch))
    for canonical, candidate in zip(closure.recurrences, recurrences):
        if candidate.pool is not canonical.pool: raise UltraNativeNeuralStateError("joint recurrence restoration changed the authorized pool")
        changes.append((canonical.__dict__, candidate.__dict__, _RECURRENT_FIELDS, canonical._epoch))
    for canonical, candidate in zip(closure.cortical, cortical):
        if (type(candidate) is not UltraCorticalControlOwner or candidate.owner_id != canonical.owner_id
                or candidate.width != canonical.width or candidate.seed != canonical.seed):
            raise UltraNativeNeuralStateError("joint cortical candidate has another canonical identity")
        changes.append((canonical.__dict__, candidate.__dict__, _CORTICAL_FIELDS, canonical._epoch))
    prepared = tuple((target, retiree, fields, epoch, tuple(target[name] for name in fields), tuple(retiree[name] for name in fields))
                     for target, retiree, fields, epoch in changes)
    aux = tuple((module.__dict__, module._buffers, buffers) for module, buffers in zip(closure.activity, activity))
    return _JointPublication(prepared, aux)


def _publish(closure, projections, recurrences, activity, cortical=()):
    """All source locks/fences held; no callback or tensor computation here."""
    plan = _publication_plan(closure, projections, recurrences, activity, cortical)
    try: plan.apply()
    except BaseException:
        plan.rollback(); raise
    return plan.retired_activity


class UltraNativeNeuralState:
    """Safe joint neural component checkpoint, explicitly not a whole brain."""
    def __init__(self, root, store, *, resources=None):
        if not isinstance(root, nn.Module) or type(store) is not UltraStateStore:
            raise TypeError("joint neural state requires an actual module and safe StateStore")
        self.root, self.store, self.resources = root, store, resources or ResourceHooks()
        self._lock, self._busy, self._closed = threading.RLock(), False, False
        self._retired, self._committed, self._error, self._receipt = [], False, None, None
        self._active_save_boundary = None

    def _inspect(self):
        closure = _inspect(self.root, max_nodes=self.store.max_nodes, metadata_budget=self.store.metadata_budget_bytes)
        scopes = {owner.paged_state_pool.owner_scope for owner in closure.projections if owner._paged_activity_state}
        scopes.update(owner.pool.owner_scope for owner in closure.recurrences if owner.pool is not None)
        if scopes and closure.ownership is None and (len(scopes) != 1 or self.store.owner_scope not in scopes):
            raise UltraNativeNeuralStateError("joint paged checkpoint must use its exact brain allocation owner scope")
        return closure

    def _cleanup(self, *, committed=None, error=None, receipt=None):
        if committed is not None: self._committed, self._error, self._receipt = committed, error, receipt
        while self._retired:
            entry = self._retired[0]
            try: entry.resource.close() if entry.close else entry.resource.release()
            except Exception as cause:
                raise UltraNativeNeuralCleanupError(len(self._retired), committed=self._committed,
                    owner=self, operation_error=self._error, receipt=self._receipt) from cause
            entry.payload = None
            self._retired.pop(0)
        self._committed, self._error, self._receipt = False, None, None

    def _retain_partial_recurrent_reads(self, closure):
        for owner in closure.recurrences:
            if owner._retired or (owner.pool is not None and owner.pool.pending_retirements):
                self._retired.append(_Retired(_RecurrentCleanup(owner), owner, True))

    @contextmanager
    def _operation(self):
        with self._lock:
            if self._closed or self._busy: raise RuntimeError("joint neural state is closed or active")
            if self._retired:
                raise UltraNativeNeuralCleanupError(len(self._retired), committed=self._committed,
                    owner=self, operation_error=self._error, receipt=self._receipt)
            self._busy = True
            try: yield
            finally: self._busy = False

    @staticmethod
    def _size(closure):
        projection_bytes = sum(owner.owned_payload_accounting()["ownedPayloadBytes"] for owner in closure.projections)
        recurrent_bytes = sum((owner.pre_neurons + owner.post_neurons) * 4 + 16 + len(owner._blocks) * 8192 +
            (0 if owner.pool is not None else sum(block.matrix.packed_authoritative_bytes +
                sum(control.nbytes for control in block.controls.values()) for block in owner._blocks.values()))
            for owner in closure.recurrences)
        activity_bytes = sum(tensor.numel() * tensor.element_size() for module in closure.activity for tensor in module._buffers.values())
        cortical_bytes = sum(owner.required_bytes(owner.width) + 4096 for owner in closure.cortical)
        return projection_bytes + recurrent_bytes + activity_bytes + cortical_bytes

    def _receipt_for(self, operation, pointer, closure):
        return {"format": FORMAT + "-receipt", "version": VERSION, "operation": operation, "committed": True,
            "pointer": pointer.record(), "projectionOwnerCount": len(closure.projections),
            "recurrentOwnerCount": len(closure.recurrences), "nativeActivityGroupCount": len(closure.activity),
            "corticalControlOwnerCount": len(closure.cortical), "corticalCursorsIncluded": False,
            "canonicalModuleIdentityPreserved": True, "activityBufferIdentityPreserved": False,
            "wholeBrainCheckpoint": False, "workspaceIncluded": False, "cursorIncluded": False,
            "samplerIncluded": False, "growthRngIncluded": False}

    def save(self, revision, *, _execution_receipts=None):
        """Persist packed authority without a payload-wide RAM snapshot."""
        return self.save_streamed(revision, _execution_receipts=_execution_receipts)

    def save_streamed(self, revision, *, _execution_receipts=None, _boundary=None):
        """Stream an exact persistent boundary while its source is fenced.

        This is a normal durable StateStore generation, not an ephemeral
        rollback. Only bounded metadata/transfer scratch is admitted here;
        disk-resident matrices and integer activity remain pinned page sources.
        Both byte-source passes and the final publication CAS run within the
        actual execution, learned-owner and activity phases. A caller already
        owning a domain snapshot boundary may supply its typed gate receipts.
        """
        if type(revision) is not int or not 0 <= revision <= _MAX: raise ValueError("joint state revision invalid")
        if _boundary is not None:
            if (type(_boundary) is not _StreamedNeuralSaveBoundary or _boundary._owner is not self
                    or _execution_receipts is not None):
                raise UltraNativeNeuralStateError("streamed neural save has a foreign or conflicting boundary")
            return _boundary.save_streamed(revision)
        with self.save_boundary(_execution_receipts=_execution_receipts) as boundary:
            return boundary.save_streamed(revision)

    @contextmanager
    def save_boundary(self, *, _execution_receipts=None, _before_fence=None):
        """Keep exact family phases active through a composing metadata CAS.

        The yielded typed boundary permits one ``save_streamed(revision)`` and
        any number of ``validate()`` calls on its original thread. It is not a
        saved receipt or caller assertion. Admission, source pins and failed
        retirement remain owned by this adapter until the context exits.
        A trusted ``_before_fence`` capture may compute the existing canonical
        checksum/metadata under these locks before its own phases would nest.
        Its result is caller data, not source-ownership proof; the composing
        owner must freeze and validate any metadata before serializing it.
        """
        if _before_fence is not None and not callable(_before_fence):
            raise TypeError("joint pre-fence capture must be callable")
        with self._operation():
            leases, original = [], None
            progress = {"partial": [], "attempted": False, "writing": False, "committed": False, "receipt": None}
            try:
                root, store, scope = self.root, self.store, self.store.owner_scope
                closure = self._inspect(); identity = closure.identity()
                with _execution(closure, "snapshot", _execution_receipts), _locked(closure), ExitStack() as device_scopes:
                    _available(closure)
                    records = _neural_tensor_records(root)
                    gpu = tuple(value for _path, value in records if value.device.type != "cpu")
                    device_read = None
                    if gpu:
                        from .ultra_device_activity import current_device_activity
                        for domain in closure.domains:
                            adapter = domain._device_adapter
                            if adapter is not None: device_scopes.enter_context(adapter.domain_activity())
                        activity = current_device_activity()
                        if activity is None:
                            raise UltraNativeNeuralStateError("GPU neural save requires its actual owned device activity scope")
                        # Pure, callback-free ALL-source fence before the
                        # first metadata/checksum/workspace admission hook.
                        device_scopes.enter_context(activity.allocator.read_fence(gpu))

                    def compact_signature(value):
                        # Resident integer/float activity is mutable even while
                        # its generation object is unchanged. Hash bounded
                        # views, not a copied array or disk-resident payload.
                        if type(value) is not array:
                            return id(value)
                        data, digest = memoryview(value).cast("B"), hashlib.sha256()
                        for start in range(0, len(data), 4096): digest.update(data[start:start + 4096])
                        return id(value), value.typecode, len(value), digest.digest()

                    def source_signature():
                        return (_signature(closure), _tensor_source_signature(root, device_read),
                            tuple(tuple(compact_signature(value) for value in
                                (owner._eligibility, owner._bias_eligibility, owner._row_stability, owner._bias_row_stability))
                                for owner in closure.projections),
                            tuple((tuple(sorted(owner._next_layer.items())), tuple((key,
                                tuple((name, id(control), control.dtype, len(control), control.bounds,
                                    id(control.pool), control._closed, compact_signature(control._data))
                                    for name, control in sorted(block.controls.items())))
                                for key, block in sorted(owner._blocks.items())))
                                for owner in closure.recurrences))

                    before = source_signature()

                    def validate_source():
                        if (self.root is not root or self.store is not store or store.owner_scope != scope
                                or self._inspect().identity() != identity or source_signature() != before):
                            raise UltraNativeNeuralStateError("joint source changed during streamed snapshot")

                    captured = None
                    if _before_fence is not None:
                        captured = _before_fence()
                        validate_source()
                        _available(closure)
                    with _fenced(closure) as capabilities, _device_source_family(self, records, progress) as prepared_family:
                        size = self.store.metadata_budget_bytes * 32 + self.store.chunk_bytes * 8 + 32768
                        leases.append(self.resources.acquire(size,
                            "Ultra complete joint neural snapshot bounded streamed metadata and transfer"))
                        for module in closure.activity: _validate_activity(module, values=True)

                        validate_source()
                        device_read = prepared_family
                        with (nullcontext() if device_read is None else device_read.validation_window()):
                            before = source_signature()
                        boundary = _StreamedNeuralSaveBoundary(self, threading.get_ident(), root, store, scope, closure,
                            capabilities, validate_source, progress, size, captured, device_read)
                        self._active_save_boundary = boundary
                        try: yield boundary
                        finally:
                            self._active_save_boundary = None
                            capabilities.clear()
            except BaseException as error:
                original = error; raise
            finally:
                if "closure" in locals(): self._retain_partial_recurrent_reads(closure)
                partial = progress["partial"]
                if partial: self._retired.append(_Retired(_StreamedSnapshotRetirement(partial), partial, True))
                for lease in reversed(leases): self._retired.append(_Retired(lease, partial))
                self._cleanup(committed=progress["committed"], error=original, receipt=progress["receipt"])

    def _save_streamed_in_boundary(self, revision, boundary):
        if type(boundary) is not _StreamedNeuralSaveBoundary or boundary._owner is not self:
            raise UltraNativeNeuralStateError("streamed neural save has a foreign boundary")
        boundary._active()
        if type(revision) is not int or not 0 <= revision <= _MAX: raise ValueError("joint state revision invalid")
        progress, closure = boundary._progress, boundary._closure
        if progress["attempted"] or progress["writing"]:
            raise UltraNativeNeuralStateError("one streamed neural generation is permitted per save boundary")
        progress["attempted"], progress["writing"] = True, True
        def saved(pointer):
            result = self._receipt_for("save", pointer, closure)
            result.update(storageMode="bounded-streamed-native-neural", streamed=True,
                transferChunkBytes=self.store.chunk_bytes, snapshotAdmissionBytes=boundary.admission_bytes)
            progress["committed"], progress["receipt"], progress["pointer"] = True, result, pointer
            return result
        try:
            boundary.validate()
            state = progress.get("composed_state")
            if state is None:
                state = _stream_capture(closure, self.store.owner_scope, boundary._capabilities,
                    self.store.chunk_bytes, progress["partial"], device_read=boundary._device_read)
            state["revision"] = revision
            boundary.validate()
            try:
                rebind = progress.get("stream_rebinder")
                pointer = self.store.save(rebind(state) if rebind is not None else _stream_paged_leaves(state, self.store.chunk_bytes), revision,
                    validate_source=boundary.validate)
            except UltraStateCommitUncertain as error:
                # A lost acknowledgement must not be mistaken for an unpublished
                # operation by the composing brain owner.
                error.receipt = saved(error.pointer)
                error.committed = True
                raise
            return saved(pointer)
        finally:
            progress["writing"] = False

    def compose_streamed(self, revision, *, sources, _execution_receipts=None):
        """Save a qualified union from exact still-held component boundaries."""
        with self.compose_boundary(sources=sources, _execution_receipts=_execution_receipts) as boundary:
            return boundary.save_streamed(revision)

    @contextmanager
    def compose_boundary(self, *, sources, _execution_receipts=None):
        """Hold source files/owners and target-only typed activity until CAS.

        Every learned target is matched by actual object identity, never a
        caller-provided ID or a saved receipt. Nested composed boundaries are
        the same exact active type and keep their own source scopes alive.
        No learned family phase is reentered; only missing actual activity is
        fenced here. All saved source bytes stay lazy verified byte sources.
        """
        if type(sources) not in (tuple, list) or not sources:
            raise UltraNativeNeuralStateError("composed neural save requires exact held component sources")
        sources = tuple(sources)
        for item in sources:
            if type(item) not in (tuple, list) or len(item) != 3:
                raise UltraNativeNeuralStateError("composed neural source tuple is invalid")
            adapter, boundary, pointer = item
            if (type(adapter) is not UltraNativeNeuralState or type(boundary) is not _StreamedNeuralSaveBoundary
                    or boundary._owner is not adapter or adapter is self or pointer is not boundary.saved_pointer):
                raise UltraNativeNeuralStateError("composed neural source lacks its exact active saved boundary")
        with self._operation():
            leases, original, capabilities = [], None, {}
            progress = {"partial": [], "attempted": False, "writing": False, "committed": False, "receipt": None}
            try:
                root, store, scope = self.root, self.store, self.store.owner_scope
                closure = self._inspect(); identity = closure.identity()
                if closure.ownership is None:
                    raise UltraNativeNeuralStateError("composed native save requires an actual qualified connected target")
                with _execution(closure, "snapshot", _execution_receipts), _locked(closure), ExitStack() as scopes:
                    families = {name: {} for name in ("projections", "recurrences", "cortical", "activity")}
                    source_ids = set()
                    for adapter, boundary, pointer in sources:
                        if id(boundary) in source_ids: raise UltraNativeNeuralStateError("composed native source boundary is duplicated")
                        source_ids.add(id(boundary))
                        with boundary.read_scope(): boundary.validate()
                        for name in families:
                            for owner in getattr(boundary._closure, name):
                                if id(owner) in families[name]: raise UltraNativeNeuralStateError("composed native owner is covered by multiple source boundaries")
                                families[name][id(owner)] = (owner, boundary)
                    for name in ("projections", "recurrences", "cortical"):
                        if set(families[name]) != {id(owner) for owner in getattr(closure, name)}:
                            raise UltraNativeNeuralStateError("composed native target has missing or foreign learned source coverage")
                    for _adapter, source_boundary, _pointer in sources:
                        for owner in (*source_boundary._closure.projections, *source_boundary._closure.recurrences, *source_boundary._closure.cortical):
                            capability = source_boundary._capabilities.get(id(owner))
                            if capability is None: raise UltraNativeNeuralStateError("composed native source lost its actual held learned capability")
                            capabilities[id(owner)] = capability
                    actual_activity = {id(owner) for owner in closure.activity}
                    if set(families["activity"]) - actual_activity:
                        raise UltraNativeNeuralStateError("composed native source has foreign retained activity")
                    extra = tuple(module for module in closure.activity if id(module) not in families["activity"])
                    marker = object()
                    for module in extra:
                        if module.__dict__.get(_FENCE) is not None: raise UltraNativeNeuralStateError("composed native target activity is already fenced")
                        _validate_activity(module)
                        module.__dict__[_FENCE] = marker
                        scopes.callback(lambda module=module: module.__dict__.pop(_FENCE, None))
                    records = _neural_tensor_records(root)
                    gpu = tuple(value for _path, value in records if value.device.type != "cpu")
                    device_read = None
                    if gpu:
                        from .ultra_device_activity import current_device_activity
                        for domain in closure.domains:
                            adapter = domain._device_adapter
                            if adapter is not None: scopes.enter_context(adapter.domain_activity())
                        activity_scope = current_device_activity()
                        if activity_scope is None:
                            raise UltraNativeNeuralStateError("composed GPU neural state needs its actual owned activity scope")
                        scopes.enter_context(activity_scope.allocator.read_fence(gpu))
                    def activity_signature():
                        return _tensor_source_signature(root, device_read)
                    before, active_values = _signature(closure), activity_signature()
                    guards = []
                    def validate():
                        for adapter, source_boundary, pointer in sources:
                            with source_boundary.read_scope():
                                source_boundary.validate()
                                if pointer is not source_boundary.saved_pointer: raise UltraNativeNeuralStateError("composed source saved pointer changed")
                        if (self.root is not root or self.store is not store or store.owner_scope != scope
                                or self._inspect().identity() != identity or _signature(closure) != before or activity_signature() != active_values):
                            raise UltraNativeNeuralStateError("composed native target alias/configuration/activity source changed")
                        if any(module.__dict__.get(_FENCE) is not marker for module in extra):
                            raise UltraNativeNeuralStateError("composed native target activity fence changed")
                        for guard in guards: guard.validate()
                    def read_scope():
                        return nullcontext() if device_read is None else device_read.validation_window()
                    def checked_validate():
                        with read_scope(): validate()
                    validate()
                    prepared_family = scopes.enter_context(_device_source_family(self, records, progress))
                    validate()
                    device_read = prepared_family
                    with read_scope(): active_values = activity_signature()
                    size = (self.store.metadata_budget_bytes + sum(adapter.store.metadata_budget_bytes for adapter, _boundary, _pointer in sources)) * 32 + max(self.store.chunk_bytes, *(adapter.store.chunk_bytes for adapter, _boundary, _pointer in sources)) * 8 + 65536
                    leases.append(self.resources.acquire(size, "Ultra composed native metadata, verified source inventory and bounded transfer"))
                    checked_validate()
                    from .ultra_verified_store_source import UltraVerifiedStoreSource
                    def retain(value, *, method):
                        self._retired.append(_Retired(value, value, method == "close"))
                    saved = {}
                    for adapter, source_boundary, pointer in sources:
                        guard = scopes.enter_context(UltraVerifiedStoreSource(adapter.store, resources=self.resources, retain=retain))
                        state = adapter.store.load(pointer, lazy=True, _verified_source=guard)
                        _validate_snapshot(state, source_boundary._closure, adapter.store.owner_scope, pointer.revision)
                        progress["partial"].append(state); guards.append(guard)
                        for name in families:
                            for owner, entry in zip(getattr(source_boundary._closure, name), state[name]):
                                saved[name, id(owner)] = entry
                        checked_validate()
                    state = {"format": FORMAT, **closure.snapshot_header(), "ownerScope": self.store.owner_scope,
                        "revision": 0, "views": closure.views}
                    for name, paths in (("projections", closure.projection_paths), ("recurrences", closure.recurrence_paths), ("cortical", closure.cortical_paths)):
                        state[name] = tuple({"ownerId": closure.owner_key(owner), "paths": aliases,
                            "state": saved[name, id(owner)]["state"]} for owner, aliases in zip(getattr(closure, name), paths))
                    activity = []
                    for module, paths, configuration in zip(closure.activity, closure.activity_paths, closure.activity_configuration):
                        entry = saved.get(("activity", id(module)))
                        buffers = {name: _stream_tensor_state(value, self.store.chunk_bytes, device_read) for name, value in module._buffers.items()} if entry is None else entry["buffers"]
                        if entry is not None and entry["configuration"] != configuration:
                            raise UltraNativeNeuralStateError("composed actual activity configuration differs from saved source")
                        activity.append({"ownerId": closure.activity_key(module), "paths": paths, "configuration": configuration, "buffers": buffers})
                    state["activity"] = tuple(activity)
                    progress["composed_state"] = state; progress["partial"].append(state)
                    source_guards = {id(guard.store): guard for guard in guards}
                    def rebind(value):
                        if type(value) is VerifiedBlob:
                            guard = source_guards.get(id(value.store))
                            if guard is None: raise UltraNativeNeuralStateError("composed byte source has a foreign saved Store")
                            return guard.byte_source(value, self.store.chunk_bytes)
                        if type(value) is dict: return {key: rebind(item) for key, item in value.items()}
                        if type(value) is tuple: return tuple(rebind(item) for item in value)
                        if type(value) is list: return [rebind(item) for item in value]
                        return value
                    progress["stream_rebinder"] = rebind
                    boundary = _StreamedNeuralSaveBoundary(self, threading.get_ident(), self.root, self.store,
                        self.store.owner_scope, closure, capabilities, validate, progress, size, _device_read=device_read)
                    self._active_save_boundary = boundary
                    try:
                        checked_validate(); yield boundary
                    finally:
                        self._active_save_boundary = None
                        capabilities.clear()
            except BaseException as error:
                original = error; raise
            finally:
                partial = progress["partial"]
                progress.pop("composed_state", None)
                progress.pop("stream_rebinder", None)
                if partial: self._retired.append(_Retired(_StreamedSnapshotRetirement(partial), partial, True))
                for lease in reversed(leases): self._retired.append(_Retired(lease, partial))
                self._cleanup(committed=progress["committed"], error=original, receipt=progress["receipt"])

    def restore(self, pointer=None, *, _execution_receipts=None):
        with self._operation():
            leases, staged_projections, staged_recurrences, staged_cortical = [], [], [], []
            retained, committed, original, receipt = None, False, None, None
            try:
                closure = self._inspect(); identity = closure.identity()
                with _execution(closure, "restore", _execution_receipts), _locked(closure):
                    _available(closure); before = _signature(closure)
                    with _fenced(closure), ExitStack() as source_scopes:
                        leases.append(self.resources.acquire(self.store.metadata_budget_bytes * 32 + self.store.chunk_bytes * 4 + 8192,
                            "Ultra joint checkpoint metadata and bounded restore transfer"))
                        if pointer is None: pointer = self.store.current_pointer()
                        elif type(pointer) is dict: pointer = StatePointer.from_record(pointer)
                        if type(pointer) is not StatePointer or pointer.owner_scope != self.store.owner_scope:
                            raise UltraNativeNeuralStateError("joint restore pointer has another allocation owner scope")
                        reader = None
                        if closure.ownership is not None:
                            from .ultra_verified_store_source import UltraVerifiedStoreSource
                            def retain_source(value, *, method):
                                self._retired.append(_Retired(value, value, method == "close"))
                            reader = source_scopes.enter_context(UltraVerifiedStoreSource(self.store,
                                resources=self.resources, retain=retain_source))
                        state = self.store.load(pointer, lazy=True) if reader is None else self.store.load(pointer, lazy=True, _verified_source=reader)
                        _validate_snapshot(state, closure, self.store.owner_scope, pointer.revision)
                        projection._byte_inventory(state, self.store, pointer)
                        resident = _resident_parts(state, closure)
                        logical = projection._logical_bytes(resident)
                        size = logical * 5 + self._size(closure) * 2 + len(closure.recurrences) * 32768 + self.store.chunk_bytes * 4
                        leases.append(self.resources.acquire(size, "Ultra joint all-owner restore candidates and activity"))
                        if self._inspect().identity() != identity or _signature(closure) != before:
                            raise UltraNativeNeuralStateError("joint source changed during restoration admission")
                        from .ultra_composite_restore_source import _verified_composite_restore_source
                        source = None if closure.ownership is None else _verified_composite_restore_source(self, closure, state, pointer, reader)
                        if source is not None: source_scopes.callback(source.close)
                        staged_activity = _prepare(closure, state, staged_projections, staged_recurrences, staged_cortical, _composite_source=source)
                        if self._inspect().identity() != identity or _signature(closure) != before:
                            raise UltraNativeNeuralStateError("joint source changed before atomic publication")
                        if reader is not None: reader.validate()
                        retained = _publish(closure, staged_projections, staged_recurrences, staged_activity, staged_cortical)
                        committed, receipt = True, self._receipt_for("restore", pointer, closure)
                return receipt
            except BaseException as error:
                original = error; raise
            finally:
                for candidate in (*staged_projections, *staged_recurrences, *staged_cortical):
                    self._retired.append(_Retired(candidate, candidate, True))
                for lease in reversed(leases): self._retired.append(_Retired(lease, retained))
                self._cleanup(committed=committed, error=original, receipt=receipt)

    def retry_cleanup(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot reenter joint neural cleanup")
            self._busy = True
            try: self._cleanup()
            finally: self._busy = False

    def close(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot close active joint neural state")
            self.retry_cleanup(); self._closed = True


def component_neural_root(result):
    """Exact factory component's neural children, without its plain memory.

    A bridge factory owns containers not directly attached to the composed
    forest. Keep its original real domain and complete actual owner inventory;
    do not weaken connected `_roots` or manufacture a global forest alias.
    """
    from .ultra_native_factory import UltraNativeFactoryResult
    if type(result) is not UltraNativeFactoryResult or result._closed or result._closing:
        raise UltraNativeNeuralStateError("component neural source needs its actual active factory lifetime")
    result.registry_domain._current()
    wrapper = nn.Module(); wrapper.roots = nn.ModuleList(tuple(result.module.children()))
    wrapper.__dict__[OWNER_REGISTRY] = tuple(sorted(result.owners, key=lambda owner: owner.owner_id))
    wrapper.__dict__[RECURRENCE_REGISTRY] = tuple(sorted(result.recurrence_owners, key=lambda owner: owner.owner_id))
    if result.cortical_owners:
        controls = tuple(module for module in wrapper.modules() if type(module) is UltraCorticalControlOwner)
        wrapper.__dict__[CORTICAL_REGISTRY] = controls; wrapper.roots.__dict__[CORTICAL_REGISTRY] = controls
    wrapper.__dict__[REGISTRY_DOMAIN] = result.registry_domain
    closure = _inspect(wrapper)
    for actual, expected in ((closure.projections, result.owners), (closure.recurrences, result.recurrence_owners), (closure.cortical, result.cortical_owners)):
        if {id(owner) for owner in actual} != {id(owner) for owner in expected}:
            raise UltraNativeNeuralStateError("component neural wrapper omitted an actual factory owner")
    return wrapper


def _roots(roots):
    roots = tuple(roots)
    if not roots: raise UltraNativeNeuralStateError("joint rollback needs actual native roots")
    from .ultra_connected_ownership import scope_for_roots, COMPOSITE_ATTRIBUTE
    ownership = scope_for_roots(roots)
    projections, recurrences, cortical, modules, domains = {}, {}, {}, {}, {}
    for root in roots:
        if ownership is None:
            closure = _inspect(root)
            projections.update((id(owner), owner) for owner in closure.projections)
            recurrences.update((id(owner), owner) for owner in closure.recurrences)
            cortical.update((id(owner), owner) for owner in closure.cortical)
            domains.update((id(domain), domain) for domain in closure.domains)
        else:
            # Connected media/views intentionally borrow modules in another of
            # the SAME six roots. Validate those aliases only after assembling
            # the actual union, never hide a missing owner behind a bare ID.
            if scope_for_roots((root,)) is not ownership:
                raise UltraNativeNeuralStateError("joint connected roots belong to different explicit forests")
            for attribute, kind, target in ((OWNER_REGISTRY, UltraTorchMatrixOwner, projections),
                    (RECURRENCE_REGISTRY, UltraSTDPSynapses, recurrences),
                    (CORTICAL_REGISTRY, UltraCorticalControlOwner, cortical)):
                actual = {id(module): module for module in root.modules() if type(module) is kind}
                declared = root.__dict__.get(attribute, ())
                if type(declared) is not tuple or {id(owner) for owner in declared} != set(actual) or len(declared) != len(actual):
                    raise UltraNativeNeuralStateError("a connected root omitted or duplicated its actual learned subtree")
                target.update(actual)
            domains.update((id(domain), domain) for domain in _domains(root))
        modules.update((id(module), module) for module in root.modules())
    wrapper = nn.Module(); wrapper.roots = nn.ModuleList(roots)
    wrapper.__dict__[OWNER_REGISTRY] = tuple(sorted(projections.values(), key=lambda owner: owner.owner_id))
    wrapper.__dict__[RECURRENCE_REGISTRY] = tuple(sorted(recurrences.values(), key=lambda owner: owner.owner_id))
    if cortical:
        controls = tuple(module for module in wrapper.modules() if type(module) is UltraCorticalControlOwner)
        wrapper.__dict__[CORTICAL_REGISTRY] = controls
        wrapper.roots.__dict__[CORTICAL_REGISTRY] = controls
    if domains: wrapper.__dict__["_ultra_native_registry_domains"] = tuple(domains.values())
    if ownership is not None:
        wrapper.__dict__[COMPOSITE_ATTRIBUTE] = ownership
        wrapper.roots.__dict__[COMPOSITE_ATTRIBUTE] = ownership
    return wrapper, tuple(modules.values())


def _stream_tensor_state(value, chunk_bytes, device_read=None):
    if value.device.type != "cpu":
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        if type(device_read) is not UltraDeviceTensorFamily:
            raise UltraNativeNeuralStateError("GPU neural bytes require their exact prepared addressed source family")
        result = device_read.tensor_record(value)
        source = result["data"]
        if device_read.chunk_bytes > chunk_bytes:
            def chunks():
                for block in source.iter_chunks():
                    for start in range(0, len(block), chunk_bytes): yield block[start:start + chunk_bytes]
            result["data"] = ByteSource(source.size, chunks)
        return result
    dtype, code = _tensor_type(value)
    width, count = value.element_size(), value.numel()
    def chunks():
        step = max(1, chunk_bytes // width)
        for start in range(0, count, step):
            part = value.detach().reshape(-1)[start:start + step].cpu()
            if (_INTEGER_RUNTIME and code in ("q", "B") and step >= 4096 and count - start >= 4096
                    and sys.gettrace is _INTEGER_TRACE and sys.getprofile is _INTEGER_PROFILE
                    and _integer_trace() is None and _integer_profile() is None):
                raw = _integer_state_bytes(value, part, code)
                if raw is not None:
                    yield raw
                    continue
            data = array(code, (float(item) if code == "f" else int(item) for item in part))
            if sys.byteorder != "little": data.byteswap()
            yield data.tobytes()
    return {"dtype": dtype, "shape": tuple(value.shape), "endianness": "little", "data": ByteSource(count * width, chunks)}


def _stream_recurrence(owner, chunk_bytes, device_read=None):
    def counter(value):
        if value.device.type == "cpu": return int(value)
        if value.dtype != torch.int64 or tuple(value.shape) != () or device_read is None:
            raise UltraNativeNeuralStateError("GPU recurrence counter lost its exact typed source geometry")
        data = b"".join(device_read.chunks(value))
        if len(data) != 8: raise UltraNativeNeuralStateError("GPU recurrence counter byte width changed")
        result = int.from_bytes(data, "little", signed=True)
        if not 0 <= result <= _MAX: raise UltraNativeNeuralStateError("GPU recurrence counter is negative or overflows its protocol")
        return result
    state = {"format": "omni-ultra-native-stdp-recurrence", "version": 1, "ownerId": owner.owner_id,
        "shape": (owner.post_neurons, owner.pre_neurons), "traceEndianness": "little",
        "storage": "paged" if owner.pool else "resident", "poolOwner": None if owner.pool is None else owner.pool.owner_scope,
        "policy": owner._policy(), "revision": owner.mutation_revision,
        "preTrace": _stream_tensor_state(owner.pre_trace, chunk_bytes, device_read)["data"],
        "postTrace": _stream_tensor_state(owner.post_trace, chunk_bytes, device_read)["data"],
        "plasticityEvents": counter(owner.plasticity_events), "decayCycles": counter(owner.decay_cycles),
        "nextLayers": tuple((row, column, value) for (row, column), value in sorted(owner._next_layer.items())), "layers": []}
    try:
        for key, block in sorted(owner._blocks.items()):
            entry = {"key": key, "controls": {}}; state["layers"].append(entry)
            entry["matrix"] = _stream_matrix(block.matrix, chunk_bytes) if owner.pool is None else block.matrix.snapshot()
            for name, control in block.controls.items():
                if owner.pool is not None: entry["controls"][name] = control.snapshot()
                else:
                    source = _stream_buffer(control._data, chunk_bytes)
                    if control.dtype == "float32" and sys.byteorder != "little":
                        def chunks(data=control._data):
                            for start in range(0, len(data), max(1, chunk_bytes // 4)):
                                part = array("f", data[start:start + max(1, chunk_bytes // 4)]); part.byteswap()
                                yield part.tobytes()
                        source = ByteSource(control.nbytes, chunks)
                    entry["controls"][name] = {"format": "omni-ultra-recurrent-control", "version": 1,
                        "dtype": control.dtype, "length": len(control), "endianness": "little",
                        "bounds": control.bounds, "mode": "resident", "state": source}
        state["layers"] = tuple(state["layers"])
        return state
    except BaseException:
        # This source owns only read pins, never the canonical owner itself.
        from .ultra_paged_connections import release_snapshot_readers
        release_snapshot_readers(state)
        raise


def _stream_capture(closure, scope, capabilities, chunk_bytes, partial, device_read=None):
    state = {"format": FORMAT, **closure.snapshot_header(), "ownerScope": scope, "revision": 0,
        "projections": [], "recurrences": [], "cortical": [], "activity": [], "views": closure.views}
    partial.append(state)
    for owner, paths in zip(closure.projections, closure.projection_paths):
        state["projections"].append({"ownerId": closure.owner_key(owner), "paths": paths,
            "state": _stream_owner(owner, chunk_bytes, capability=capabilities[id(owner)])})
    for owner, paths in zip(closure.recurrences, closure.recurrence_paths):
        state["recurrences"].append({"ownerId": closure.owner_key(owner), "paths": paths, "state": _stream_recurrence(owner, chunk_bytes, device_read)})
    from .ultra_torch_cortex import CONTROL_FORMAT, VERSION as CONTROL_VERSION
    for owner, paths in zip(closure.cortical, closure.cortical_paths):
        value = {"format": CONTROL_FORMAT, "version": CONTROL_VERSION, "owner_id": owner.owner_id,
            "width": owner.width, "revision": owner.revision, "seed": owner.seed, "learning_rate": owner.learning_rate,
            "codes": {role: {name: _stream_buffer(owner.codes[role][name], chunk_bytes)
                for name in CONTROL_NAMES} for role in CORTICAL_ROLES},
            "remainders": {role: {name: _stream_buffer(owner.remainders[role][name], chunk_bytes)
                for name in CONTROL_NAMES} for role in CORTICAL_ROLES}}
        state["cortical"].append({"ownerId": closure.owner_key(owner), "paths": paths, "state": value})
    for module, paths, configuration in zip(closure.activity, closure.activity_paths, closure.activity_configuration):
        state["activity"].append({"ownerId": closure.activity_key(module), "paths": paths, "configuration": configuration,
            "buffers": {name: _stream_tensor_state(value, chunk_bytes, device_read) for name, value in module._buffers.items()}})
    for name in ("projections", "recurrences", "cortical", "activity"): state[name] = tuple(state[name])
    return state


class UltraNativeNeuralMutationSnapshot:
    """Exact logical-batch rollback for projections, STDP and router/LIF state."""
    _cleanup = UltraNativeNeuralState._cleanup
    _operation = UltraNativeNeuralState._operation
    _retain_partial_recurrent_reads = UltraNativeNeuralState._retain_partial_recurrent_reads

    def __init__(self, root, modules, reserve):
        self.root, self.modules, self.reserve = root, modules, reserve
        self._lock, self._busy, self._closed = threading.RLock(), False, False
        self._retired, self._committed, self._error, self._receipt = [], False, None, None
        self._state = self._state_store = self._disk_checkpoint = self._disk_snapshot = None
        self._admissions = []
        self._learning_rng = None
        self._learning_prepared = None
        self._learning_outcome = None
        self.byte_count, self.storage_mode, self.snapshot_backend = 0, "reserved-cpu-packed-bytes", "ultra-native-joint-neural-memory"
        self.metadata_budget, self.max_nodes = 131072 + len(modules) * 8192, max(100000, len(modules) * 16)
        self.scope = "ultra-neural-rollback:" + uuid.uuid4().hex

    def _inspect(self): return _inspect(self.root, max_nodes=self.max_nodes, metadata_budget=self.metadata_budget)

    def _admit(self, size, purpose):
        if self.reserve is not None: return _Admission(self.reserve(size))
        owner = (*self.closure.projections, *self.closure.recurrences)[0]
        return owner.resources.acquire(size, purpose)

    def _bridge(self):
        owner=(*self.closure.projections,*self.closure.recurrences,*self.closure.cortical)[0]
        return ResourceHooks(lambda size,purpose:self._admit(size,purpose),lambda lease:lease.release(),
            device_allocator=owner.resources.device_allocator)

    @contextmanager
    def _capture_device_boundary(self):
        records=_neural_tensor_records(self.root)
        gpu=tuple((path,value)for path,value in records if value.device.type!="cpu")
        if not gpu:
            yield None
            return
        from .ultra_device_activity import require_device_activity
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        resources=self._bridge();require_device_activity(resources)
        family=UltraDeviceTensorFamily(resources,gpu,chunk_bytes=65536)
        retirement=_Retired(_DeviceFamilyRetirement(family),family,True)
        self._retired.append(retirement)  # Actual family custody BEFORE its first callback/entry.
        with family:yield family
        self._retired.remove(retirement)  # Only its real close RETURN releases this parent claim.

    @classmethod
    def capture(cls, roots, *, reserve=None, disk_directory=None, disk_reserve=None, disk_allocate=None,
                disk_chunk_bytes=4 * 1024 * 1024, include_all_uint8=False):
        del include_all_uint8  # Unknown auxiliaries are rejected, never silently omitted.
        root, modules = _roots(tuple(roots))
        result = cls(root, modules, reserve)
        try: result._capture(disk_directory, disk_reserve, disk_allocate, disk_chunk_bytes)
        except BaseException as error:
            try: result.close()
            except BaseException as cleanup: raise cleanup from error
            raise
        from .optimizers import _BATCH_SNAPSHOTS
        active = _BATCH_SNAPSHOTS.get()
        if active is not None: active.append(result)
        return result

    @classmethod
    def capture_in_learning(cls, roots, execution_receipts, *, reserve=None, disk_directory=None,
                            disk_reserve=None, disk_allocate=None, disk_chunk_bytes=4 * 1024 * 1024):
        """Exact fixed-topology participant, before native waves/derivative markers.

        This does not capture plain substrate, a brain cursor, or the host's
        separate training RNG. The domain-owned private growth RNG is joined.
        """
        root, modules = _roots(tuple(roots))
        result = cls(root, modules, reserve)
        try:
            result._capture(disk_directory, disk_reserve, disk_allocate, disk_chunk_bytes,
                _learning_receipts=execution_receipts)
            result._prepare_learning_recovery(execution_receipts)
        except BaseException as error:
            try: result.close()
            except BaseException as cleanup: raise cleanup from error
            raise
        from .optimizers import _BATCH_SNAPSHOTS
        active = _BATCH_SNAPSHOTS.get()
        if active is not None: active.append(result)
        return result

    def _capture(self, directory, disk_reserve, disk_allocate, chunk_bytes, *, _execution_receipts=None,
                 _learning_receipts=None):
        self.closure = self._inspect(); self.identity = self.closure.identity()
        scopes = {owner.paged_state_pool.owner_scope for owner in self.closure.projections if owner._paged_activity_state}
        scopes.update(owner.pool.owner_scope for owner in self.closure.recurrences if owner.pool is not None)
        if self.closure.ownership is None:
            if len(scopes) > 1: raise UltraNativeNeuralStateError("joint rollback cannot combine foreign brain allocation scopes")
            if scopes: self.scope = next(iter(scopes))
        partial = []
        try:
            scope = (_execution(self.closure, "snapshot", _execution_receipts) if _learning_receipts is None else
                _learning_execution(self.closure, _learning_receipts))
            with scope, _locked(self.closure):
                _available(self.closure); before = _signature(self.closure)
                with _fenced(self.closure) as capabilities, self._capture_device_boundary() as device_read:
                    if _learning_receipts is not None:
                        self._admissions.append(self._admit(131072 * len(self.closure.domains),
                            "Ultra admitted private CPU growth RNG logical-batch rollback"))
                        values = []
                        for domain in self.closure.domains:
                            generator = domain.generator
                            if type(generator) is not torch.Generator or generator.device.type != "cpu":
                                raise UltraNativeNeuralStateError("joint rollback requires the domain's exact private CPU generator")
                            state = generator.get_state()
                            if state.numel() > 65536: raise UltraNativeNeuralStateError("private growth RNG state exceeds its admitted protocol")
                            values.append((domain, generator, state.clone()))
                        self._learning_rng = tuple(values)
                    payload = UltraNativeNeuralState._size(self.closure)
                    self.byte_count = payload * 3 + self.metadata_budget * 32 + 8192
                    try: admission = self._admit(self.byte_count, "Ultra complete joint logical-batch RAM snapshot")
                    except Exception:
                        if directory is None or not callable(disk_reserve): raise
                        self._capture_disk(before, capabilities, partial, directory, disk_reserve, disk_allocate, chunk_bytes,
                            device_read=device_read)
                        self._validate_learning_rng()
                        return
                    self._admissions.append(admission)
                    for module in self.closure.activity: _validate_activity(module, values=True)
                    if self._inspect().identity() != self.identity or _signature(self.closure) != before:
                        raise UltraNativeNeuralStateError("joint source changed during logical-batch snapshot admission")
                    self._state = _capture(self.closure, self.scope, 0, capabilities, partial,device_read=device_read)
                    if self._inspect().identity() != self.identity or _signature(self.closure) != before:
                        raise UltraNativeNeuralStateError("joint source changed through logical-batch snapshot")
                    self._validate_learning_rng()
        except BaseException:
            self._retain_partial_recurrent_reads(self.closure)
            if partial: self._retired.append(_Retired(projection._SnapshotRetirement(partial), partial, True))
            raise

    def _validate_learning_rng(self):
        for domain, generator, state in self._learning_rng or ():
            if domain.generator is not generator or not torch.equal(generator.get_state(), state):
                raise UltraNativeNeuralStateError("private domain growth RNG changed during joint capture")

    def _prepare_learning_recovery(self, receipts):
        """Own every restore allocation BEFORE a mixed forward may mutate."""
        projections, recurrences, controls, succeeded = [], [], [], False
        try:
            with self._operation(), _learning_execution(self.closure, receipts) as validate, _locked(self.closure):
                if self._inspect().identity() != self.identity:
                    raise UltraNativeNeuralStateError("learning participant topology changed before recovery preparation")
                _available(self.closure); before = _signature(self.closure)
                with _fenced(self.closure):
                    self._admissions.append(self._admit(self.byte_count + 131072 * len(self.closure.domains),
                        "Ultra prepaid complete mixed neural learning recovery candidates"))
                    state = self._state if self._disk_checkpoint is None else self._state_store.load(lazy=True)
                    _validate_snapshot(state, self.closure, self.scope, 0)
                    if self._state_store is not None:
                        projection._byte_inventory(state, self._state_store, self._state_store.current_pointer())
                    activity = _prepare(self.closure, state, projections, recurrences, controls)
                    generators = []
                    for domain, _generator, data in self._learning_rng:
                        generator = torch.Generator(device="cpu"); generator.set_state(data)
                        generators.append((domain, generator))
                    if self._inspect().identity() != self.identity or _signature(self.closure) != before:
                        raise UltraNativeNeuralStateError("mixed neural source changed during prepaid recovery preparation")
                    self._validate_learning_rng(); validate()
                    self._learning_prepared = (tuple(projections), tuple(recurrences), tuple(controls), activity, tuple(generators))
                    succeeded = True
        finally:
            if not succeeded:
                for owner in (*projections, *recurrences, *controls): self._retired.append(_Retired(owner, owner, True))

    def accept_in_learning(self, execution_receipts):
        """Acknowledge one successfully committed global attempt before close."""
        with self._operation(), _learning_execution(self.closure, execution_receipts):
            if self._learning_prepared is None or self._learning_outcome is not None:
                raise UltraNativeNeuralStateError("mixed neural attempt was already consumed or not prepared")
            self._learning_outcome = "accepted"

    @property
    def learning_restored(self): return self._learning_outcome == "restored"

    @property
    def learning_accepted(self): return self._learning_outcome == "accepted"

    def _restore_prepaid_learning(self, execution_receipts):
        committed, original = False, None
        with self._operation():
            if self._learning_prepared is None or self._learning_outcome is not None:
                raise UltraNativeNeuralStateError("mixed neural rollback is one-shot per prepared attempt")
            try:
                with _learning_execution(self.closure, execution_receipts) as validate, _locked(self.closure):
                    try:
                        if self._inspect().identity() != self.identity:
                            raise UltraNativeNeuralStateError("mixed neural topology changed inside a fixed-topology attempt")
                        with _learning_recovery_fenced(self.closure):
                            projections, recurrences, controls, activity, generators = self._learning_prepared
                            # Only bounded metadata tuple/dictionary work now;
                            # all owners, pagepins, trace tensors and RNGs exist.
                            plan = _publication_plan(self.closure, projections, recurrences, activity, controls)
                            old_generators = tuple((domain, domain.generator) for domain, _generator in generators)
                            validate()
                            try:
                                plan.apply()
                                for domain, generator in generators: domain.__dict__["generator"] = generator
                            except BaseException:
                                plan.rollback()
                                for domain, generator in old_generators: domain.__dict__["generator"] = generator
                                raise
                            self._learning_outcome = "restored"
                            committed = True
                            for domain in self.closure.domains: domain._execution_gate.clear_recovery(self)
                    except BaseException:
                        if not committed:
                            for domain in self.closure.domains: domain._execution_gate.block_recovery(self)
                        raise
            except BaseException as error:
                original = error
                raise
            finally:
                if committed:
                    projections, recurrences, controls, _activity, _generators = self._learning_prepared
                    self._learning_prepared = None
                    for owner in (*projections, *recurrences, *controls): self._retired.append(_Retired(owner, owner, True))
                    self._cleanup(committed=True, error=original,
                        receipt={"operation": "prepaid-learning-rollback", "learningCommitted": False, "recoveryCommitted": True})

    def resume_recovery(self):
        """Explicit retry after an invariant/resource cleanup kept reads paused."""
        with ExitStack() as stack:
            receipts = tuple((domain, stack.enter_context(domain._execution_gate.recovery_write(self)))
                for domain in self.closure.domains)
            return self.restore_in_learning(receipts)

    def _capture_disk(self, before, capabilities, partial, directory, disk_reserve, disk_allocate, chunk_bytes,*,device_read=None):
        if type(chunk_bytes) is not int or not 8 <= chunk_bytes <= 16 * 1024 * 1024:
            raise UltraNativeNeuralStateError("joint disk rollback needs a bounded transfer chunk")
        payload = UltraNativeNeuralState._size(self.closure)
        payload += sum(owner.owned_payload_accounting().get("pagedPayloadBytes", 0) for owner in self.closure.projections)
        payload += sum(block.matrix.packed_authoritative_bytes + sum(value.nbytes for value in block.controls.values())
            for owner in self.closure.recurrences if owner.pool is not None for block in owner._blocks.values())
        if disk_allocate is not None:
            if not callable(disk_allocate): raise TypeError("joint rollback drive allocator must be callable")
            grant = disk_allocate(payload, "Ultra joint neural rollback", ".packed-rollback")
            if grant is not None:
                if not callable(getattr(grant, "release", None)):
                    raise TypeError("joint rollback drive grants must retain a releasable ownership receipt")
                self._retired.append(_Retired(grant))
                raise UltraNativeNeuralStateError("single-file drive grants cannot authorize a joint multi-file StateStore")
        self._admissions.append(self._admit(self.metadata_budget * 32 + chunk_bytes * 8 + 32768,
            "Ultra bounded joint disk rollback transfer"))
        directory = Path(directory).absolute()
        probe = disk_reserve(4096, "Ultra first joint rollback immutable file")
        first, spill = [], None
        if probe is None: disk_reserve(payload * 2 + self.metadata_budget * 2 + 262144, "Ultra joint rollback storage")
        else:
            if any(not callable(getattr(probe, method, None)) for method in ("bind_path", "commit", "release")):
                if callable(getattr(probe, "release", None)): self._retired.append(_Retired(probe))
                raise UltraNativeNeuralStateError("joint spill admission must be a checker or real per-file lease")
            first.append(probe)
            def spill(size, purpose):
                if first:
                    if size > 4096: raise UltraNativeNeuralStateError("first joint state file exceeds its spill grant")
                    return first.pop()
                return disk_reserve(size, purpose)
        try:
            target = _prepare_cache_directory(directory) / ("ultra-neural-rollback-" + uuid.uuid4().hex)
            self._state_store = UltraStateStore.create_ephemeral(target, self.scope, metadata_budget_bytes=self.metadata_budget,
                payload_budget_bytes=max(1, payload * 3), chunk_bytes=chunk_bytes, max_nodes=self.max_nodes, reserve_spill=spill)
        except BaseException as error:
            abandoned = getattr(error, "retirement_owner", None)
            if type(abandoned) is UltraStateStore: self._state_store = abandoned
            if first: self._retired.append(_Retired(first.pop()))
            raise
        if self._inspect().identity() != self.identity or _signature(self.closure) != before:
            raise UltraNativeNeuralStateError("joint source changed before streamed rollback capture")
        for module in self.closure.activity: _validate_activity(module, values=True)
        state = _stream_capture(self.closure, self.scope, capabilities, chunk_bytes, partial,device_read)
        self._state_store.save(_stream_paged_leaves(state, chunk_bytes), 0)
        if self._inspect().identity() != self.identity or _signature(self.closure) != before:
            raise UltraNativeNeuralStateError("joint source changed through streamed rollback capture")
        retirement=_Retired(projection._SnapshotRetirement(partial),partial,True)
        self._retired.append(retirement)
        if device_read is None:self._cleanup()
        else:
            # The original addressed GPU family is intentionally STILL held
            # by _capture_device_boundary. Retire only this disk-read source;
            # generic cleanup must not close the live outer family early.
            retirement.resource.close();self._retired.remove(retirement)
        partial.clear()
        self._disk_checkpoint = UltraNativeNeuralState(self.root, self._state_store, resources=self._bridge())
        self.storage_mode, self.snapshot_backend = "private-disk-packed-snapshot", "ultra-native-joint-neural-state-store"

    def restore_in_learning(self, execution_receipts):
        """After waves/derivative consumers unwind, without dropping the writer."""
        return self._restore_prepaid_learning(execution_receipts)

    def restore(self, *, _learning_receipts=None):
        if _learning_receipts is not None: return self._restore_prepaid_learning(_learning_receipts)
        if self._learning_rng is not None:
            raise UltraNativeNeuralStateError("prepared mixed learning requires restore_in_learning with its actual writer")
        with self._operation():
            if self._disk_checkpoint is not None and _learning_receipts is None and self._learning_rng is None:
                try: self._disk_checkpoint.restore()
                except UltraNativeNeuralCleanupError as error:
                    error.retirement_owner = self; raise
                return
            staged_projections, staged_recurrences, staged_cortical, retained = [], [], [], None
            committed, original, admissions = False, None, []
            try:
                closure = self._inspect()
                if closure.identity() != self.identity: raise UltraNativeNeuralStateError("joint batch topology changed after capture")
                scope = (_execution(closure, "restore") if _learning_receipts is None else
                    _learning_execution(closure, _learning_receipts))
                with scope as validate_writer, _locked(closure):
                    _available(closure); before = _signature(closure)
                    # The retained RNG admission covers these bounded CPU
                    # state copies too. Seal them before any restore callback.
                    rng_before = tuple((domain, domain.generator, domain.generator.get_state().clone())
                        for domain, _generator, _state in self._learning_rng or ())
                    with _fenced(closure):
                        admissions.append(self._admit(self.byte_count, "Ultra joint logical-batch atomic restore candidates"))
                        state = self._state
                        if self._disk_checkpoint is not None:
                            state = self._state_store.load(lazy=True)
                            projection._byte_inventory(state, self._state_store, self._state_store.current_pointer())
                        _validate_snapshot(state, closure, self.scope, 0)
                        generators = []
                        for domain, _generator, data in self._learning_rng or ():
                            staged_rng = torch.Generator(device="cpu"); staged_rng.set_state(data)
                            generators.append((domain, staged_rng))
                        if self._inspect().identity() != self.identity or _signature(closure) != before:
                            raise UltraNativeNeuralStateError("joint batch source changed during restore admission")
                        activity = _prepare(closure, state, staged_projections, staged_recurrences, staged_cortical)
                        if self._inspect().identity() != self.identity or _signature(closure) != before:
                            raise UltraNativeNeuralStateError("joint batch source changed before restoration publication")
                        if any(domain.generator is not previous or not torch.equal(previous.get_state(), data)
                                for domain, previous, data in rng_before):
                            raise UltraNativeNeuralStateError("domain growth RNG changed during joint restore admission")
                        if _learning_receipts is not None: validate_writer()
                        plan = _publication_plan(closure, staged_projections, staged_recurrences, activity, staged_cortical)
                        try:
                            plan.apply()
                            for domain, generator in generators: domain.__dict__["generator"] = generator
                        except BaseException:
                            plan.rollback()
                            for domain, generator, _state in rng_before: domain.__dict__["generator"] = generator
                            raise
                        retained = (plan.retired_activity, rng_before)
                        committed = True
            except BaseException as error: original = error; raise
            finally:
                for candidate in (*staged_projections, *staged_recurrences, *staged_cortical): self._retired.append(_Retired(candidate, candidate, True))
                for admission in admissions: self._retired.append(_Retired(admission, retained))
                self._cleanup(committed=committed, error=original)

    def retry_cleanup(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot reenter joint rollback cleanup")
            self._busy = True
            try:
                self._cleanup()
                if self._disk_checkpoint is not None:
                    try: self._disk_checkpoint.retry_cleanup()
                    except UltraNativeNeuralCleanupError as error:
                        error.retirement_owner = self; raise
            finally: self._busy = False

    @property
    def state_store(self): return self._state_store

    def close(self):
        with self._lock:
            if self._closed: return
            if self._busy: raise RuntimeError("cannot close active joint rollback")
            blocked = tuple(domain for domain in getattr(self, "closure", ()).domains
                if domain._execution_gate._recovery_owner is self) if hasattr(self, "closure") else ()
            if any(not domain.lifetime._closed for domain in blocked):
                from .ultra_native_execution import UltraExecutionRecoveryRequired
                raise UltraExecutionRecoveryRequired(self)
            for domain in blocked: domain._execution_gate.clear_recovery(self)
            self._busy = True
            try:
                if self._learning_prepared is not None:
                    projections, recurrences, controls, _activity, _generators = self._learning_prepared
                    self._learning_prepared = None
                    for owner in (*projections, *recurrences, *controls): self._retired.append(_Retired(owner, owner, True))
                if self._disk_checkpoint is not None:
                    try: self._disk_checkpoint.close()
                    except UltraNativeNeuralCleanupError as error:
                        error.retirement_owner = self; raise
                    self._disk_checkpoint = None
                if self._state_store is not None:
                    self._retired.append(_Retired(_EphemeralRetirement(self._state_store), self._state_store, True))
                    self._state_store = None
                if self._state is not None:
                    state, self._state = self._state, None
                    self._retired.append(_Retired(projection._SnapshotRetirement(state), state, True))
                learning_participant = self._learning_rng is not None
                self._learning_rng = None
                for admission in self._admissions: self._retired.append(_Retired(admission))
                self._admissions.clear()
                self._cleanup(committed=self._learning_outcome is not None,
                    receipt={"operation": "mixed-learning-participant-close", "learningCommitted": self._learning_outcome == "accepted",
                        "recoveryCommitted": self._learning_outcome == "restored"} if learning_participant else None)
                self._closed = True
            finally: self._busy = False


__all__ = ["UltraNativeNeuralState", "UltraNativeNeuralStateError", "UltraNativeNeuralCleanupError", "UltraNativeNeuralMutationSnapshot"]
