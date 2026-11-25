"""One Standard regional owner's native16 bottom-up/top-down sensory leaves."""
from contextlib import contextmanager
import hashlib
import math
import weakref

import torch
from torch import nn

from .native_sensory_feedback import NativeSensoryFeedback, sensory_output_scope
from .standard_sensory_layout import standard_sensory_layout

_CONNECTED_KEY = object()
_CONNECTED_BINDINGS = weakref.WeakSet()


class _ConnectedSensoryBinding:
    """Runtime-only attachment to an exact registered same-brain leaf route."""
    def __init__(self, key, owner, route, region, runtime, hub, components):
        if key is not _CONNECTED_KEY: raise TypeError("connected sensory bindings are privately issued")
        self.owner = owner
        self.route = tuple((weakref.ref(node), index, weakref.ref(item), item.identity,
            weakref.ref(node.decoder), weakref.ref(node.modalities)) for node, index, item in route)
        self.region, self.runtime, self.hub = weakref.ref(region), weakref.ref(runtime), weakref.ref(hub)
        self.decoder, self.sensory = weakref.ref(region.decoder), weakref.ref(runtime._modules["sensory"])
        self.components = tuple(weakref.ref(component) for component in components)
        _CONNECTED_BINDINGS.add(self)

    def require(self, sensory, component=None):
        if type(self) is not _ConnectedSensoryBinding or self not in _CONNECTED_BINDINGS:
            raise ValueError("Standard connected sensory binding was not issued")
        root = self.owner.require_root()
        current = root
        for node_ref, index, region_ref, identity, decoder_ref, hub_ref in self.route:
            node, region = node_ref(), region_ref()
            if (node is not current or region is None or region.identity != identity
                    or node.decoder is not decoder_ref() or node.modalities is not hub_ref()
                    or index >= len(node.decoder.regions) or node.decoder.regions[index] is not region):
                raise ValueError("Standard connected sensory route changed")
            current = (node.nested or {}).get(region.identity.region_id)
            if current is not None and (region.decoder is not current.decoder or region.modalities is not current.modalities):
                raise ValueError("Standard connected sensory nested route changed")
        region, runtime, hub, decoder = self.region(), self.runtime(), self.hub(), self.decoder()
        if (region is None or runtime is None or hub is None or decoder is None or self.sensory() is not sensory
                or region.decoder is not decoder or region.modalities is not hub or hub.config is not region.config
                or decoder.config is not region.config or decoder._modules.get("standard_regional") is not runtime
                or runtime._modules.get("sensory") is not sensory or sensory._runtime() is not runtime
                or runtime._closed or runtime.width != region.config.d_model
                or region.__dict__.get("_standard_resource_policy") is not self.owner.policy
                or region.__dict__.get("_standard_core_pager") is not self.owner.pager
                or getattr(runtime.reserve, "__self__", None) is not self.owner.policy
                or getattr(runtime.reserve, "__func__", None) is not getattr(self.owner.policy.reserve_ram, "__func__", None)
                or sensory.__dict__.get("_connected_binding") is not self):
            raise ValueError("Standard connected sensory leaf was replaced or retired")
        from .standard_native_factory import selected_standard_descriptor
        descriptor = selected_standard_descriptor(region.config)
        if (descriptor is None or runtime.regions != descriptor["regional"]["regions"]
                or runtime.revisits != descriptor["regional"]["revisits"]):
            raise ValueError("Standard connected sensory leaf lost its original descriptor")
        names = ("vision", "image", "audio", "video")
        for name, reference in zip(names, self.components):
            actual = reference()
            back = None if actual is None else actual.__dict__.get("_standard_sensory_feedback")
            if actual is None or getattr(hub, name) is not actual or type(back) is not weakref.ReferenceType or back() is not sensory:
                raise ValueError("Standard connected sensory component identity changed")
        if component is not None and not any(reference() is component for reference in self.components):
            raise ValueError("Standard connected sensory reference belongs to another component")
        return runtime, decoder


class _ConnectedSensoryOwner:
    def __init__(self, brain, connected):
        self.brain, self.connected = weakref.ref(brain), weakref.ref(connected)
        self.decoder, self.hub, self.config = brain.decoder, brain.modalities, brain.config
        self.policy, self.pager = brain.resource_policy, brain.core_pager
        from .offload import ResourcePolicy
        if type(self.policy) is not ResourcePolicy:
            raise ValueError("connected Standard attachment needs its actual shared ResourcePolicy")
        self.reserve, self.ledger = ResourcePolicy.reserve_ram, self.policy.shared_ledger
        self.widths, self.root_shape = tuple(connected.decoder.widths), (brain.config.d_model, brain.config.idea_dim)
        self.active, self.closed, self.lease, self.bindings = False, False, None, []
        self.reservation_pending, self.reservation_error = False, None

    def require_root(self):
        brain, connected = self.brain(), self.connected()
        if (not self.active or self.closed or brain is None or connected is None
                or brain.__dict__.get("_standard_connected_sensory_owner") is not self
                or brain._connected_regions is not connected or brain.decoder is not self.decoder
                or connected.__dict__.get("_standard_connected_sensory_owner") is not self
                or connected.decoder is not self.decoder or brain.modalities is not self.hub
                or connected.modalities is not self.hub or brain.config is not self.config
                or brain.resource_policy is not self.policy or brain.core_pager is not self.pager
                or tuple(connected.decoder.widths) != self.widths
                or (brain.config.d_model, brain.config.idea_dim) != self.root_shape):
            raise ValueError("Standard connected sensory root changed or is not active")
        return connected

    def close(self):
        if self.closed: return
        self.active = False
        try:
            if self.lease is not None: self.lease.release(); self.lease = None
            if self.reservation_pending:
                error = RuntimeError("Standard sensory metadata reservation failed before return; unresolved custody retained")
                error.retirement_owner, error.operation_error = self, self.reservation_error
                raise error
            self.closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise

    def known_pre_admission_refusal(self, error):
        from .offload import NeuralStateResourcePause
        if type(error) is not NeuralStateResourcePause: return False
        traceback = error.__traceback__
        while traceback is not None:
            frame = traceback.tb_frame
            if frame.f_code is self.reserve.__code__ and frame.f_locals.get("self") is self.policy:
                status = frame.f_locals.get("status")
                return ("lease" not in frame.f_locals and type(status) is dict
                    and type(error.status) is dict and error.status == status and status.get("memoryPressure") is True)
            traceback = traceback.tb_next
        return False


def _connected_leaves(connected, route=()):
    from .full_merge import LoadedConnectedRegions, validate_connected_descriptor
    from .connected_regions import ConnectedOmniDecoder, ConnectedModalityHub, NativeRegion
    from .modalities import ModalityHub, TinyVisionEncoder, TinyImageImagination, TinyAudioCodec, TinyVideoImagination
    from .standard_native_factory import selected_standard_descriptor
    from .standard_regional import standard_regional_for
    if (type(connected) is not LoadedConnectedRegions or type(connected.decoder) is not ConnectedOmniDecoder
            or type(connected.modalities) is not ConnectedModalityHub
            or connected.modalities.connected_decoder is not connected.decoder):
        raise ValueError("Standard attachment needs the actual loaded connected graph")
    declarations = validate_connected_descriptor(connected.descriptor)["regions"]
    if len(declarations) != len(connected.decoder.regions): raise ValueError("connected sensory declaration changed")
    kinds = (TinyVisionEncoder, TinyImageImagination, TinyAudioCodec, TinyVideoImagination)
    for index, (region, declaration) in enumerate(zip(connected.decoder.regions, declarations)):
        if (type(region) is not NativeRegion or region.identity.region_id != declaration["regionId"]
                or region.identity.parent_id != declaration["parentId"]
                or region.identity.generation_sha256 != declaration["generationSha256"]):
            raise ValueError("connected sensory region provenance changed")
        path = (*route, (connected, index, region))
        nested = (connected.nested or {}).get(region.identity.region_id)
        if type(region.decoder) is ConnectedOmniDecoder:
            if nested is None or nested.decoder is not region.decoder or nested.modalities is not region.modalities:
                raise ValueError("connected sensory nested ownership changed")
            yield from _connected_leaves(nested, path)
            continue
        if nested is not None: raise ValueError("ordinary sensory leaf acquired an undeclared nested owner")
        descriptor, runtime = selected_standard_descriptor(region.config), standard_regional_for(region.decoder)
        if descriptor is None:
            if runtime is not None: raise ValueError("ordinary native16 leaf cannot silently become Standard")
            continue
        if runtime is None or type(region.modalities) is not ModalityHub or region.modalities.config is not region.config:
            raise ValueError("declared Standard sensory leaf omitted its original registered owner/hub")
        if (runtime.regions != descriptor["regional"]["regions"] or runtime.revisits != descriptor["regional"]["revisits"]):
            raise ValueError("Standard connected regional geometry differs from its original descriptor")
        components = tuple(getattr(region.modalities, name) for name in ("vision", "image", "audio", "video"))
        if any(type(component) is not kind for component, kind in zip(components, kinds)):
            raise ValueError("Standard connected sensory leaf replaced an original component")
        yield path, region, runtime, region.modalities, components


def bind_connected_standard_sensory(brain, connected):
    """Attach an unpublished real root; never serialize/reuse binding authority."""
    from .brain import AdaptiveBrain
    if (type(brain) is not AdaptiveBrain or brain._connected_regions is not connected
            or brain.decoder is not connected.decoder or brain.modalities is not connected.modalities):
        raise ValueError("Standard connected attachment needs its actual registered brain/root")
    old = brain.__dict__.get("_standard_connected_sensory_owner")
    if old is not None:
        if type(old) is not _ConnectedSensoryOwner: raise ValueError("foreign connected sensory custody")
        if old.brain() is not brain or old.connected() is not connected:
            raise ValueError("connected sensory custody belongs to another original brain/graph")
        old.require_root()
        for binding in old.bindings: binding.require(binding.sensory())
        return
    def signature():
        digest, count = hashlib.sha256(), 0
        for path, region, runtime, hub, components in _connected_leaves(connected):
            count += 1
            sensory = runtime._modules.get("sensory")
            if type(sensory) is not StandardSensoryFeedback or sensory._runtime() is not runtime:
                raise ValueError("Standard connected sensory child changed before admission")
            for value in (brain, connected, brain.decoder, brain.modalities, brain.config, brain.resource_policy,
                          brain.core_pager, region, region.config, region.decoder, runtime, runtime._modules,
                          sensory, sensory.heads, sensory.heads._modules, hub, *components):
                digest.update(id(value).to_bytes(16, "little"))
            for name, projection in sensory.heads._modules.items():
                digest.update(name.encode("utf-8")); digest.update(id(projection).to_bytes(16, "little"))
            for node, index, item in path:
                digest.update(id(node).to_bytes(16, "little")); digest.update(index.to_bytes(16, "little"))
                digest.update(id(item).to_bytes(16, "little"))
            digest.update(region.config.native_architecture["sha256"].encode("ascii"))
        return digest.digest(), count
    before, count = signature()
    if not count: return  # Ordinary descriptor1/2 connected roots remain unchanged.
    owner = _ConnectedSensoryOwner(brain, connected)
    try:
        brain.__dict__["_standard_connected_sensory_owner"] = owner  # retain BEFORE quota callbacks
        if connected.__dict__.get("_standard_connected_sensory_owner") is not None:
            raise ValueError("connected sensory graph already has another original root owner")
        connected.__dict__["_standard_connected_sensory_owner"] = owner
        from .offload import ResourcePolicy, NeuralStateResourcePause, _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        target = owner.policy.reserve_ram
        if getattr(target, "__self__", None) is not owner.policy or getattr(target, "__func__", None) is not owner.reserve:
            raise ValueError("Standard connected sensory RAM target is not the original policy method")
        owner.reservation_pending = True
        try:
            owner.lease = owner.reserve(owner.policy, 8192 * count, "Standard retained connected sensory binding metadata")
        except BaseException as error:
            owner.reservation_error = error
            # The authentic policy's typed quota refusal commits no lease.
            # Arbitrary pre-return failures remain conservative unknowns.
            if owner.known_pre_admission_refusal(error): owner.reservation_pending = False
            raise
        if (type(owner.lease) is not _PolicyResourceLease or type(owner.lease._lease) is not SharedAllocationLease
                or owner.lease._lease.ledger is not owner.ledger or owner.lease._lease.kind != "ram"):
            raise ValueError("Standard sensory RAM reservation returned a foreign allocation owner")
        owner.reservation_pending = False
        if signature() != (before, count): raise ValueError("Standard connected sensory graph changed during admission")
        seen = set()
        for path, region, runtime, hub, components in _connected_leaves(connected):
            sensory = runtime._modules.get("sensory")
            if type(sensory) is not StandardSensoryFeedback or sensory._runtime() is not runtime:
                raise ValueError("Standard connected sensory child is not its actual regional owner")
            if (id(runtime) in seen or any("_standard_sensory_feedback" in component.__dict__ for component in components)
                    or "_brain" in sensory.__dict__ or "_connected_binding" in sensory.__dict__):
                raise ValueError("Standard connected attachment cannot copy or replace an existing binding")
            seen.add(id(runtime))
            owner.bindings.append(_ConnectedSensoryBinding(_CONNECTED_KEY, owner, path, region, runtime, hub, components))
        for binding in owner.bindings:
            sensory = binding.sensory()
            sensory.__dict__["_connected_binding"] = binding
            sensory.__dict__["_components"] = binding.components
            reference = weakref.ref(sensory)
            for component in binding.components: component().__dict__["_standard_sensory_feedback"] = reference
        owner.active = True  # callback-free, only after ALL actual attachments exist
        for binding in owner.bindings: binding.require(binding.sensory())
    except BaseException as operation:
        try: owner.close()
        except BaseException as cleanup:
            cleanup.operation_error = operation
            raise
        raise


def close_connected_standard_sensory(host):
    owner = host.__dict__.get("_standard_connected_sensory_owner")
    if owner is None: return
    if type(owner) is not _ConnectedSensoryOwner: raise ValueError("foreign connected sensory retirement owner")
    if owner.brain() is not host and owner.connected() is not host:
        raise ValueError("connected sensory retirement belongs to another actual host")
    owner.close()


class StandardSensoryFeedback(NativeSensoryFeedback, nn.Module):
    """Shares the actual regional RAM owner, pager and issued birth generator.

    Its parent admits all declared metadata/leaves before constructing this
    child. Each real operation separately admits its retained activity. It has
    no autonomous decoder, external weights, hidden data or semantic roles.
    """
    def __init__(self, runtime, width, channels, *, generator):
        super().__init__()
        from .model import PackedAdaptiveBitLinear, native_packed_initialization
        self.idea_dim, self.channels, self._runtime = width, channels, weakref.ref(runtime)
        self.heads = nn.ModuleDict()
        with native_packed_initialization(generator):
            for spec in standard_sensory_layout(width, channels):
                self.heads[spec["name"]] = PackedAdaptiveBitLinear(spec["inputFeatures"], spec["outputFeatures"],
                    bias=True, scale=1. / math.sqrt(spec["inputFeatures"]))

    @contextmanager
    def _activity(self, size, device):
        runtime, decoder = self._require_runtime()
        decoder_modules = None if decoder is None else decoder._modules
        parent_modules, own_modules, heads, reserve = runtime._modules, self._modules, self.heads, runtime.reserve
        head_modules = heads._modules
        projections = tuple(head_modules.items())
        with runtime._operation("sensory-feedback"):
            runtime._admit_device(size, device)
            custody = runtime._acquire(size, "Standard retained same-brain sensory feedback")
            try:
                after_runtime, after_decoder = self._require_runtime()
                if (self._runtime() is not runtime or runtime._modules is not parent_modules
                        or parent_modules.get("sensory") is not self or runtime.reserve is not reserve
                        or self._modules is not own_modules or self.heads is not heads
                        or heads._modules is not head_modules or tuple(head_modules.items()) != projections
                        or after_runtime is not runtime or after_decoder is not decoder
                        or decoder is not None and decoder._modules is not decoder_modules):
                    raise ValueError("Standard sensory source changed during resource admission")
            except BaseException:
                custody.close()
                raise
            with sensory_output_scope(self, custody) as output:
                yield output

    def _require_runtime(self):
        runtime = self._runtime()
        if (runtime is None or runtime.__dict__.get("_modules", {}).get("sensory") is not self
                or runtime.width != self.idea_dim):
            raise ValueError("Standard sensory source changed during resource admission")
        binding = self.__dict__.get("_connected_binding")
        if binding is not None:
            if type(binding) is not _ConnectedSensoryBinding: raise ValueError("foreign connected sensory binding")
            return binding.require(self)
        if "_brain" not in self.__dict__: return runtime, None  # Direct bounded operator, not an attached brain.
        brain_ref, hub_ref, decoder_ref = (self.__dict__.get(key) for key in ("_brain", "_hub", "_decoder"))
        if any(type(reference) is not weakref.ReferenceType for reference in (brain_ref, hub_ref, decoder_ref)):
            raise ValueError("Standard sensory owner has no original registered brain binding")
        brain, hub, decoder = brain_ref(), hub_ref(), decoder_ref()
        if (brain is None or hub is None or decoder is None or brain.modalities is not hub
                or brain.decoder is not decoder or hub.config is not brain.config
                or decoder.__dict__.get("_modules", {}).get("standard_regional") is not runtime):
            raise ValueError("Standard sensory source changed from its original registered decoder")
        return runtime, decoder

    @staticmethod
    def _retain(value, custody):
        return custody.retain(value)


def sensory_feedback_for(component):
    """Resolve only the factory-bound original owner; never infer from a tier."""
    reference = component.__dict__.get("_standard_sensory_feedback")
    if reference is None:
        return getattr(component, "ultra_regional", None)
    if type(reference) is not weakref.ReferenceType:
        raise ValueError("Standard sensory component has no exact original binding")
    owner = reference()
    if type(owner) is not StandardSensoryFeedback:
        raise ValueError("Standard sensory component lost its actual same-brain owner")
    runtime, _decoder = owner._require_runtime()
    if runtime._closed:
        raise ValueError("Standard sensory component cannot read a retired or replaced owner")
    bindings = owner.__dict__.get("_components", ())
    if not any(type(binding) is weakref.ReferenceType and binding() is component for binding in bindings):
        raise ValueError("Standard sensory binding belongs to a different original component")
    connected = owner.__dict__.get("_connected_binding")
    if connected is not None:
        if type(connected) is not _ConnectedSensoryBinding: raise ValueError("foreign connected sensory binding")
        connected.require(owner, component)
        return owner
    brain_ref, hub_ref = owner.__dict__.get("_brain"), owner.__dict__.get("_hub")
    if type(brain_ref) is not weakref.ReferenceType or type(hub_ref) is not weakref.ReferenceType:
        raise ValueError("Standard sensory component has no original brain/hub binding")
    brain, hub = brain_ref(), hub_ref()
    if brain is None or hub is None or brain.modalities is not hub or hub.config is not brain.config:
        raise ValueError("Standard sensory component belongs to another original brain/hub")
    return owner


__all__ = ["StandardSensoryFeedback", "sensory_feedback_for", "bind_connected_standard_sensory", "close_connected_standard_sensory"]
