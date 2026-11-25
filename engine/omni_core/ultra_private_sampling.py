"""One-brain private MCP activity, with no process-global RNG transaction.

The actual native weights and memory are borrowed read-only. Only known small
recurrent controls, derived recall frontiers and fresh invocation metadata are
owned here. This is not another brain, a shallow memory clone or a chat resume.
"""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import torch

from .generation_invocation import GenerationInvocation, GenerationMetadataOwner
from .parameter_diagnostics import native_parameter_read_only
from .ultra_app_activity import native_activity_scope
from .ultra_native_cortical_runtime import execution_read, _domains
from .ultra_private_recall import UltraPrivateRecallOwner


_ACTIVE = "_ultra_private_sampling_owner"
_ABSENT = object()
_RETAINED_FRAMES = set()


class UltraPrivateSamplingCleanupError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.operation_error = owner, cause
        super().__init__("private Ultra sampling retains retryable invocation cleanup ownership")


class _FrameRetirement:
    def __init__(self, frame):
        self.frame = frame

    def close(self):
        if self.frame is None:
            return
        try:
            self.frame.close_ultra_activity()
        except BaseException as cause:
            _RETAINED_FRAMES.add(self)
            raise UltraPrivateSamplingCleanupError(self, cause) from cause
        self.frame = None
        _RETAINED_FRAMES.discard(self)


@contextmanager
def private_ultra_sampling_activity(brain, *, cancelled, fresh_activity=False):
    from .connected_regions import NativeRegion

    if brain.__dict__.get(_ACTIVE) is not None:
        raise RuntimeError("private Ultra sampling cannot recursively enter its live brain")
    roots = tuple(getattr(brain, name) for name in (
        "decoder", "memory_bridge", "idea_adapter", "liquid", "router", "modalities"))
    if not _domains(brain.decoder):
        raise ValueError("private Ultra sampling requires the actual admitted native execution domain")
    modules = {id(module): module for root in roots for module in root.modules()}
    owners = [brain, *(module for module in modules.values() if isinstance(module, NativeRegion))]
    controls, observers, seen = [], [], set()
    for owner in owners:
        if isinstance(getattr(owner, "liquid_state", None), torch.Tensor):
            controls.append((owner, "liquid_state", owner.liquid_state))
        population = getattr(getattr(owner, "router", None), "population", None)
        if population is not None and id(population) not in seen:
            seen.add(id(population))
            for name in ("membrane", "spike_count"):
                if isinstance(getattr(population, name, None), torch.Tensor):
                    controls.append((population, name, getattr(population, name)))
            observers.append((population, population.__dict__.get("_native_spike_observer", _ABSENT)))
        synapses = getattr(getattr(owner, "router", None), "synapses", None)
        for name in ("pre_trace", "post_trace"):
            if isinstance(getattr(synapses, name, None), torch.Tensor):
                controls.append((synapses, name, getattr(synapses, name)))
    named = tuple((str(index) + ":" + name, module) for index, root in enumerate(roots)
                  for name, module in root.named_modules() if isinstance(module, GenerationMetadataOwner))
    # Shared native modules are named once. A fresh MCP request must not inherit
    # the main turn's accepted prompt, cortical cursor or tool observations.
    unique = {}
    for name, module in named:
        unique.setdefault(id(module), (name, module))
    named = tuple(unique.values())
    frame = GenerationInvocation(named, restored={name: {} for name, _module in named})
    modes = [(module, module.training) for module in modules.values()]
    size = 16384 + len(modules) * 256 + sum(value.numel() * value.element_size()
        for _owner, _name, value in controls)
    marker = object()
    brain.__dict__[_ACTIVE] = marker
    try:
        with ExitStack() as scopes:
            # Fence native writes and hold real topology before any admission
            # callback can try to reenter the same live main-turn controls.
            scopes.enter_context(native_parameter_read_only())
            scopes.enter_context(execution_read(brain.decoder, kind="private-mcp"))
            scopes.enter_context(native_activity_scope(brain))
            scopes.enter_context(brain.resource_policy.reserve_ram(size, "Ultra private native MCP activity"))
            cleanup = scopes.enter_context(ExitStack())
            cleanup.callback(_FrameRetirement(frame).close)
            scopes.enter_context(frame.activate())
            for module, mode in modes:
                cleanup.callback(setattr, module, "training", mode)
                module.training = False
            for owner, name, value in controls:
                cleanup.callback(setattr, owner, name, value)
                setattr(owner, name, torch.zeros_like(value) if fresh_activity else value.detach().clone())
            for population, observer in observers:
                def restore(population=population, observer=observer):
                    if observer is _ABSENT:
                        population.__dict__.pop("_native_spike_observer", None)
                    else:
                        population.__dict__["_native_spike_observer"] = observer
                cleanup.callback(restore)
                population.__dict__["_native_spike_observer"] = None
            memories = {id(brain.memory): brain.memory}
            connected = getattr(brain, "_connected_regions", None)
            if connected is not None:
                memories.update((id(memory), memory) for _name, memory in connected.iter_memories())
            views = {}
            for identity, memory in memories.items():
                view = UltraPrivateRecallOwner(memory, cancelled)
                cleanup.callback(view.close)
                views[identity] = view

            def regional_views(regions):
                if regions is None:
                    return
                for region in regions.decoder.regions:
                    memory = regions.memories[region.identity.region_id]
                    cleanup.callback(region.attach_recall, region._recall)
                    view, slots = views[id(memory)], region.config.working_memory_slots
                    region.attach_recall(lambda cue, view=view, slots=slots: view.consume(cue, slots))
                for nested in (regions.nested or {}).values():
                    regional_views(nested)

            regional_views(connected)
            yield SimpleNamespace(memory=views[id(brain.memory)], invocation=frame)
    finally:
        if brain.__dict__.get(_ACTIVE) is marker:
            del brain.__dict__[_ACTIVE]


__all__ = ["private_ultra_sampling_activity"]
