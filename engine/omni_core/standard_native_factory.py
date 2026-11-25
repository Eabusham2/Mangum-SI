"""New-Standard joins to the existing brain, pager and constructor RNG.

An absent/old birth descriptor is a strict no-op. This is not a conversion,
second model, source-read capability or runtime-availability override.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import threading
import weakref

from .standard_native_architecture import validate_standard_native_architecture

_ISSUED_BIRTH = ContextVar("omni_standard_issued_birth", default=None)
_GEOMETRY_KEY = object()


class _GeometryRetirement:
    """Only actual replacement/retired roots, held by their original Brain."""
    def __init__(self, key, brain, owner, pager):
        if key is not _GEOMETRY_KEY: raise ValueError("Standard geometry cleanup is privately issued")
        self.brain, self.owner, self.pager = weakref.ref(brain), owner, pager

    def retry_cleanup(self):
        if self.owner is not None and hasattr(self.owner, "_lock"): self.owner.retry_cleanup()

    def close(self):
        if self.owner is not None:
            if hasattr(self.owner, "_lock"): self.owner.close()
            self.owner = None
        if self.pager is not None:
            self.pager.close()
            self.pager = None


class _Birth:
    def __init__(self, config, descriptor, generator):
        self.config, self.descriptor, self.generator = config, descriptor, generator
        self.thread, self.active_root = threading.get_ident(), None
        self.region_entered = False
        self.region_registered = False


class StandardBirthCleanupError(RuntimeError):
    def __init__(self, brain):
        super().__init__("new Standard constructor retirement needs exact retry")
        self.retirement_owner, self.committed = brain, False


def selected_standard_descriptor(config):
    value = getattr(config, "native_architecture", None)
    if type(value) is not dict or value.get("formatVersion") != 5:
        return None
    return validate_standard_native_architecture(value)


@contextmanager
def standard_native_initialization(config):
    descriptor = selected_standard_descriptor(config)
    if descriptor is None:
        yield None
        return
    if _ISSUED_BIRTH.get() is not None:
        raise RuntimeError("cannot reenter an issued Standard birth scope")
    import torch
    from .model import native_packed_initialization
    seed = getattr(config, "seed", None)
    if type(seed) is not int:
        raise ValueError("new Standard birth needs its actual integer initialization seed")
    owned_seed = int.from_bytes(hashlib.sha256(("omni-standard-native16-birth-v1:" + str(seed)).encode()).digest()[:8], "little") & ((1 << 63) - 1)
    generator = torch.Generator(device="cpu").manual_seed(owned_seed)
    token = _ISSUED_BIRTH.set(_Birth(config, descriptor, generator))
    try:
        with native_packed_initialization(generator):
            yield generator
    finally:
        _ISSUED_BIRTH.reset(token)


def construct_standard_regional(brain, *, generator):
    """Direct birth keeps its original brain/pager/hub contract."""
    return _construct_standard_regional(brain, generator=generator, connected_leaf=False)


@contextmanager
def standard_region_initialization(region, config):
    """One actual retained leaf, including saved expert destination replay."""
    from .connected_regions import NativeRegion
    if type(region) is not NativeRegion: raise ValueError("Standard regional scope needs its actual NativeRegion")
    with standard_native_initialization(config) as generator:
        if generator is None:
            yield None
            return
        issued = _ISSUED_BIRTH.get()
        issued.active_root = region  # BEFORE this leaf's first model allocation
        try: yield generator
        finally: issued.active_root = None


def require_standard_region_initialization(region, config, generator):
    issued = _ISSUED_BIRTH.get()
    if (type(issued) is not _Birth or issued.config is not config or issued.generator is not generator
            or issued.thread != threading.get_ident() or issued.active_root is not region
            or issued.descriptor != selected_standard_descriptor(config) or issued.region_entered):
        raise ValueError("retained Standard leaf needs its exact issued configuration/generator scope")
    issued.region_entered = True


def construct_standard_region(region, *, generator):
    """Construct ONLY an actual retained leaf, never a synthetic leaf Brain."""
    from .connected_regions import NativeRegion
    if type(region) is not NativeRegion:
        raise ValueError("Standard connected birth needs its actual NativeRegion")
    return _construct_standard_regional(region, generator=generator, connected_leaf=True)


def _construct_standard_regional(brain, *, generator, connected_leaf):
    descriptor = selected_standard_descriptor(brain.config)
    if descriptor is None:
        if generator is not None:
            raise ValueError("old native birth cannot acquire a new Standard constructor generator")
        return None
    issued = _ISSUED_BIRTH.get()
    if (type(issued) is not _Birth or issued.config is not brain.config or issued.generator is not generator
            or issued.thread != threading.get_ident() or issued.descriptor != descriptor):
        raise ValueError("new Standard birth needs its exact active issued constructor generator/configuration")
    if ((issued.active_root is not brain or not issued.region_entered if connected_leaf else issued.active_root is not None)
            or brain.__dict__.get("_standard_native_birth_retirements")):
        raise RuntimeError("cannot reenter Standard construction or bypass pending retirement")
    if connected_leaf:
        if issued.region_registered or "_recall" not in brain.__dict__ or "_learn_memory" not in brain.__dict__:
            raise RuntimeError("Standard leaf must finish its original owners and register exactly once")
        issued.region_registered = True
    from .native_core_paging import current_native_core_pager
    from .standard_regional import StandardRegionalRevisiting
    decoder = brain.decoder
    if connected_leaf:
        pager, policy, device = (brain._standard_core_pager, brain._standard_resource_policy,
            brain._standard_construction_device)
    else:
        pager, policy, device = brain.core_pager, brain.resource_policy, brain.device
    from .modalities import ModalityHub, TinyVisionEncoder, TinyImageImagination, TinyAudioCodec, TinyVideoImagination
    hub = getattr(brain, "modalities", None)
    kinds = (("vision", TinyVisionEncoder), ("image", TinyImageImagination), ("audio", TinyAudioCodec), ("video", TinyVideoImagination))
    if type(hub) is not ModalityHub or hub.config is not brain.config:
        raise ValueError("new Standard birth needs its actual same-brain modality hub")
    components = tuple(getattr(hub, name, None) for name, _kind in kinds)
    if any(type(component) is not kind or "_standard_sensory_feedback" in component.__dict__
            for component, (_name, kind) in zip(components, kinds)):
        raise ValueError("new Standard sensory birth needs all four original unbound native components")
    brain_reference, hub_reference, decoder_reference = weakref.ref(brain), weakref.ref(hub), weakref.ref(decoder)
    modules = decoder._modules
    if (current_native_core_pager() is not pager or getattr(decoder, "native_core_pager", None) is not pager
            or getattr(decoder.config, "d_model", None) != descriptor["shape"]["dModel"]
            or type(modules) is not dict or "standard_regional" in modules):
        raise ValueError("new Standard regional birth needs its exact original decoder/pager construction")
    from .model import OmniDecoder
    if (connected_leaf and type(decoder) is not OmniDecoder
            or not connected_leaf and getattr(brain, "_connected_regions", None) is not None):
        raise ValueError("direct Standard birth cannot replace preserved connected-parent regional owners")
    reserve = getattr(policy, "reserve_ram", None)
    if not callable(reserve):
        raise ValueError("new Standard birth needs its actual shared RAM admission owner")
    regional = descriptor["regional"]
    owner, before = None, generator.get_state()
    issued.active_root = brain
    try:
        # Retain the exact instance even if __init__ itself raises during
        # retirement. Its held admission cannot disappear with a failed ctor.
        owner = object.__new__(StandardRegionalRevisiting)
        StandardRegionalRevisiting.__init__(owner, regional["width"], regions=regional["regions"], revisits=regional["revisits"],
            owner_id="decoder.standard_regional", reserve=reserve, generator=generator,
            modality_channels=descriptor["shape"]["modalityChannels"])
        owner.to(device)
        sensory = owner._modules.get("sensory")
        from .standard_sensory import StandardSensoryFeedback
        if type(sensory) is not StandardSensoryFeedback or sensory._runtime() is not owner:
            raise ValueError("Standard birth omitted its declared actual sensory owners")
        component_references = tuple(weakref.ref(component) for component in components) if not connected_leaf else None
        reference = weakref.ref(sensory) if not connected_leaf else None
        if (issued is not _ISSUED_BIRTH.get() or brain.config is not issued.config
                or brain.decoder is not decoder
                or connected_leaf and (brain._standard_core_pager is not pager or brain._standard_resource_policy is not policy
                    or brain._standard_construction_device != device)
                or not connected_leaf and (brain.core_pager is not pager or brain.resource_policy is not policy
                    or brain.device != device or getattr(brain, "_connected_regions", None) is not None)
                or decoder._modules is not modules or "standard_regional" in modules
                or decoder.config is not issued.config or decoder.config.d_model != regional["width"]
                or getattr(decoder, "native_core_pager", None) is not pager
                or current_native_core_pager() is not pager or selected_standard_descriptor(brain.config) != descriptor):
            raise ValueError("Standard birth source/owner changed during callback-producing admission")
        if (brain.modalities is not hub or hub.config is not issued.config
                or any(getattr(hub, name, None) is not component or "_standard_sensory_feedback" in component.__dict__
                    for component, (name, _kind) in zip(components, kinds))):
            raise ValueError("Standard birth sensory source changed during callback-producing admission")
        # Callback-free module registration: a global registration hook cannot
        # replace this issued owner between validation and publication.
        if not connected_leaf:
            sensory.__dict__["_components"] = component_references
            sensory.__dict__["_brain"] = brain_reference
            sensory.__dict__["_hub"] = hub_reference
            sensory.__dict__["_decoder"] = decoder_reference
            for component in components:
                component.__dict__["_standard_sensory_feedback"] = reference
        # A leaf is not a brain. Its sensory attachment is issued only after
        # the actual root owns the completed registered connected graph.
        modules["standard_regional"] = owner
    except BaseException:
        generator.set_state(before)
        if owner is not None and hasattr(owner, "_lock"):
            try:
                owner.close()
            except BaseException as cleanup:
                brain.__dict__.setdefault("_standard_native_birth_retirements", []).append(owner)
                raise StandardBirthCleanupError(brain) from cleanup
        raise
    finally:
        if not connected_leaf: issued.active_root = None
    return owner


def bind_standard_working_pager(decoder, pager):
    """Called by the actual existing pager configuration, not a second budget."""
    if "standard_regional" not in decoder._modules:
        return
    from .standard_regional import standard_regional_for
    owner = standard_regional_for(decoder)
    if selected_standard_descriptor(decoder.config) is None:
        raise ValueError("new Standard regional owner has no explicit original birth descriptor")
    owner.working_pager = pager


def construct_standard_geometry_regional(brain, config, roots, *, generator):
    """Same isolated Brain, issued replacement roots; never a facade Brain."""
    import sys
    from .geometry_candidate_application import apply_isolated_geometry_candidate
    caller = sys._getframe(1)
    if caller.f_code is not apply_isolated_geometry_candidate.__code__ or caller.f_locals.get("brain") is not brain:
        raise ValueError("Standard geometry construction belongs to the actual isolated application")
    descriptor = selected_standard_descriptor(config)
    if descriptor is None:
        if selected_standard_descriptor(brain.config) is not None:
            raise ValueError("Standard geometry cannot erase its original descriptor")
        return None
    from .model import OmniDecoder
    from .modalities import ModalityHub, TinyVisionEncoder, TinyImageImagination, TinyAudioCodec, TinyVideoImagination
    from .native_core_paging import current_native_core_pager
    from .standard_regional import StandardRegionalRevisiting
    issued, pager = _ISSUED_BIRTH.get(), current_native_core_pager()
    original = brain.config, brain.decoder, brain.modalities, brain.core_pager, brain.resource_policy, brain.device
    decoder, hub = roots["decoder"], roots["modalities"]
    modules, components = decoder._modules, tuple(getattr(hub, name) for name in ("vision", "image", "audio", "video"))
    if (type(issued) is not _Birth or issued.config is not config or issued.generator is not generator
            or issued.thread != threading.get_ident() or issued.active_root is not None
            or selected_standard_descriptor(brain.config) is None or type(decoder) is not OmniDecoder
            or decoder is brain.decoder or decoder.config is not config or type(hub) is not ModalityHub
            or hub is brain.modalities or hub.config is not config or pager is None or pager is brain.core_pager
            or decoder.native_core_pager is not pager or "standard_regional" in modules
            or brain.__dict__.get("_standard_native_birth_retirements")
            or any(type(component) is not kind or "_standard_sensory_feedback" in component.__dict__ for component, kind in
                zip(components, (TinyVisionEncoder, TinyImageImagination, TinyAudioCodec, TinyVideoImagination)))):
        raise ValueError("Standard geometry lost its original Brain or issued replacement roots")
    regional = descriptor["regional"]
    owner = object.__new__(StandardRegionalRevisiting)
    # The actual original Brain retains the partial constructor BEFORE quota.
    pending = brain.__dict__.setdefault("_standard_native_birth_retirements", [])
    retirement = _GeometryRetirement(_GEOMETRY_KEY, brain, owner, pager)
    pending.append(retirement)
    issued.active_root = brain
    try:
        StandardRegionalRevisiting.__init__(owner, regional["width"], regions=regional["regions"], revisits=regional["revisits"],
            owner_id="decoder.standard_regional", reserve=brain.resource_policy.reserve_ram, generator=generator,
            modality_channels=descriptor["shape"]["modalityChannels"])
        owner.to(brain.device)
        if (issued is not _ISSUED_BIRTH.get() or issued.active_root is not brain
                or any(getattr(brain, name) is not value for name, value in zip(
                    ("config", "decoder", "modalities", "core_pager", "resource_policy", "device"), original))
                or roots["decoder"] is not decoder or roots["modalities"] is not hub
                or decoder.config is not config or hub.config is not config or decoder._modules is not modules
                or current_native_core_pager() is not pager or decoder.native_core_pager is not pager
                or "standard_regional" in modules or issued.descriptor != selected_standard_descriptor(config)
                or tuple(getattr(hub, name) for name in ("vision", "image", "audio", "video")) != components):
            raise ValueError("Standard geometry source changed through constructor admission")
        from .standard_sensory import StandardSensoryFeedback
        sensory = owner._modules["sensory"]
        if type(sensory) is not StandardSensoryFeedback or sensory._runtime() is not owner:
            raise ValueError("Standard geometry omitted its actual native16 sensory child")
        sensory.__dict__.update(_components=tuple(weakref.ref(value) for value in components),
            _brain=weakref.ref(brain), _hub=weakref.ref(hub), _decoder=weakref.ref(decoder))
        reference = weakref.ref(sensory)
        for component in components: component.__dict__["_standard_sensory_feedback"] = reference
        modules["standard_regional"] = owner
        return retirement
    except BaseException:
        try:
            if hasattr(owner, "_lock"): owner.close()
            retirement.owner = None
        except BaseException as cleanup:
            raise StandardBirthCleanupError(brain) from cleanup
        # The enclosing construction scope still owns the pager. Its actual
        # application except tail retires it AFTER that scope has unwound.
        raise
    finally:
        issued.active_root = None


def settle_standard_geometry_regional(brain, value):
    """Retain unknown retirement; discard no original learned state on failure."""
    import sys
    from .geometry_candidate_application import apply_isolated_geometry_candidate
    from .standard_regional import StandardRegionalRevisiting
    caller = sys._getframe(1)
    if caller.f_code is not apply_isolated_geometry_candidate.__code__ or caller.f_locals.get("brain") is not brain:
        raise ValueError("Standard geometry settlement needs its actual original application")
    if value is None:
        # A constructor can fail before RETURN. Recover only its same privately
        # retained pager/Brain carrier, never an unrelated Root retirement.
        matching = [item for item in brain.__dict__.get("_standard_native_birth_retirements", ())
            if type(item) is _GeometryRetirement and item.brain() is brain and item.pager is caller.f_locals.get("pager")]
        if not matching: return
        if len(matching) != 1: raise ValueError("Standard geometry has ambiguous original cleanup custody")
        value = matching[0]
    if type(value) not in (StandardRegionalRevisiting, _GeometryRetirement):
        raise ValueError("Standard geometry settlement has another owner's retirement")
    pending = brain.__dict__.setdefault("_standard_native_birth_retirements", [])
    if type(value) is StandardRegionalRevisiting:
        original = caller.f_locals["original"]
        if value is not original["decoder"]._modules.get("standard_regional"):
            raise ValueError("Standard geometry can retire only its actual displaced original owner")
        retirement = _GeometryRetirement(_GEOMETRY_KEY, brain, value, original["core_pager"])
        pending.append(retirement)
    else:
        retirement = value
        if retirement.brain() is not brain or retirement not in pending:
            raise ValueError("Standard geometry lost its actual retained preparation")
    owner = retirement.owner
    live = owner is not None and brain.decoder._modules.get("standard_regional") is owner
    if live:
        sensory = owner._modules["sensory"]
        if (sensory._require_runtime() != (owner, brain.decoder) or owner.width != brain.config.d_model
                or retirement.pager is not brain.core_pager):
            raise ValueError("Standard geometry adoption lost the actual loaded same-Brain bindings")
        # The actual adopted roots now own this pager/metadata. This is not
        # a close ACK and never releases their live storage.
        retirement.owner = retirement.pager = None
    else:
        try: retirement.close()
        except BaseException as cleanup:
            # The original Brain still strongly owns this exact carrier; a
            # native pager/metadata exception alone must not lose that receiver.
            raise StandardBirthCleanupError(brain) from cleanup
    pending.remove(retirement)
    if not pending: brain.__dict__.pop("_standard_native_birth_retirements", None)


def close_standard_regional(brain):
    from .connected_execution import require_connected_finalization_settled
    require_connected_finalization_settled(brain)
    from .connected_execution_owner import require_standard_adoption_settled, retry_standard_adoption_settlement
    retry_standard_adoption_settlement(brain)  # original observer/FILE cleanup only, before any source retirement
    require_standard_adoption_settled(brain)
    from .standard_regional_learning import retry_standard_learning_cleanup
    retry_standard_learning_cleanup(brain)
    pending = brain.__dict__.get("_standard_native_birth_retirements")
    while pending:
        pending[0].retry_cleanup()
        pending[0].close()
        pending.pop(0)
    brain.__dict__.pop("_standard_native_birth_retirements", None)
    from .standard_sensory import close_connected_standard_sensory
    close_connected_standard_sensory(brain)
    from .standard_connected_learning import close_standard_selected_participants
    close_standard_selected_participants(brain)  # bindings revoked BEFORE metadata cleanup callbacks
    decoder = getattr(brain, "decoder", None)
    if decoder is None or "standard_regional" not in getattr(decoder, "_modules", {}):
        return
    from .standard_regional import standard_regional_for
    # close() refuses live private/derivative activity and retains failed
    # retirement custody. Do not clear any history to make unload succeed.
    standard_regional_for(decoder).close()


__all__ = ["selected_standard_descriptor", "standard_native_initialization", "construct_standard_regional",
    "standard_region_initialization", "require_standard_region_initialization", "construct_standard_region",
    "bind_standard_working_pager", "close_standard_regional"]
