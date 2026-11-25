"""Actual trusted app-call slices for one already-loaded native Ultra host.

This never loads a brain, selects a device, wraps an extension/provider method
table or holds an execution gate. CPU/ordinary tiers call their original body
directly. An unprepared accelerator owner pauses before its body. Explicit
worker callbacks leave both device modes, then resume the original scope.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from types import GeneratorType

import torch

from .ultra_device_activity import current_device_activity
from .ultra_temporal import UltraTemporalPause


_COMMANDS = frozenset(("chat", "resume_chat", "feedback", "idle_cycle", "train", "ingest", "teach_fact",
    "consolidate_pending_chat_learning", "learn_action_result", "learn_supplementary_capabilities",
    "learn_tool_route_experience", "generate_modality", "generate_neural_speech", "observe_live_packet",
    "condition_live_packet", "_modality_idea", "_modality_idea_evidence", "save"))
_CALLBACKS = frozenset(("progress", "stream_callback", "cancel_check", "steer_check", "chat_control_callback",
    "suspension_check", "suspend_callback", "preview_callback", "cancelled"))


def _adapter(brain):
    from .ultra_fresh_device import require_fresh_device_visible
    require_fresh_device_visible(brain)
    if getattr(getattr(brain, "config", None), "hardware_tier", None) != "ultra-workstation": return None
    if torch.device(getattr(brain, "device", "cpu")).type == "cpu": return None
    from .ultra_native_brain_host import UltraNativeBrainHost, MODULE_NAMES
    from .ultra_native_device import UltraNativeDeviceAdapter
    host = getattr(brain, "_ultra_native_host", None)
    adapter = getattr(host, "_device_adapter", None)
    from .ultra_connected_host import UltraConnectedBrainHost
    if type(host) is UltraConnectedBrainHost:
        from .ultra_connected_device import UltraConnectedDeviceCoordinator
        if (type(adapter) is not UltraConnectedDeviceCoordinator or adapter.host is not host
                or host.resources.policy is not brain.resource_policy or host.result is None
                or any(getattr(brain, name, None) is not host.result.module._modules.get(name) for name in MODULE_NAMES)
                or getattr(brain, "memory", None) is not getattr(host.result.module, "memory", None)):
            raise UltraTemporalPause("Ultra app connected command requires its exact loaded host/coordinator")
        return adapter.require()
    if (type(host) is not UltraNativeBrainHost or type(adapter) is not UltraNativeDeviceAdapter
            or adapter.host is not host or not adapter.prepared or adapter._closed
            or host.resources.policy is not brain.resource_policy or host.result is None
            or any(getattr(brain, name, None) is not host.result.module._modules.get(name) for name in MODULE_NAMES)
            or getattr(brain, "memory", None) is not getattr(host.result.module, "memory", None)):
        raise UltraTemporalPause("Ultra app accelerator command requires its exact prepared loaded native host; no implicit load or CPU fallback")
    return adapter


def native_activity_scope(brain):
    adapter = _adapter(brain)
    return nullcontext() if adapter is None else adapter.domain_activity()


def native_module_activity_scope(root):
    """Actual decoder iterator slices, independent of any worker wrapper."""
    from .ultra_fresh_device import require_fresh_module_visible
    require_fresh_module_visible(root)
    domain = root.__dict__.get("_ultra_native_registry_domain")
    if domain is None: return nullcontext()
    from .ultra_native_factory import UltraRegistryDomain
    if type(domain) is not UltraRegistryDomain:
        from .ultra_connected_ownership import UltraCompositeDomain
        if type(domain) is not UltraCompositeDomain:
            raise UltraTemporalPause("native iterator has a foreign execution domain")
        coordinator = getattr(domain, "_device_coordinator", None)
        if coordinator is not None:
            from .ultra_connected_device import UltraConnectedDeviceCoordinator
            if (type(coordinator) is not UltraConnectedDeviceCoordinator or coordinator.result.domain is not domain
                    or not any(module is root for module in coordinator.result.module.modules())):
                raise UltraTemporalPause("native connected iterator cannot borrow another composite device lifetime")
            return coordinator.domain_activity()
        if any(child._device_adapter is not None for child in domain.domains):
            raise UltraTemporalPause("connected accelerator iterator needs its actual aggregate device coordinator")
        return nullcontext()
    adapter = domain._device_adapter
    if adapter is None: return nullcontext()
    if adapter.result is not domain.lifetime or not any(module is root for module in domain.lifetime.module.modules()):
        raise UltraTemporalPause("native iterator cannot borrow an unrelated device allocation lifetime")
    return adapter.domain_activity()


def _outside(callback):
    @wraps(callback)
    def invoke(*args, **kwargs):
        activity = current_device_activity()
        if activity is None: return callback(*args, **kwargs)
        with activity.external_callback(): return callback(*args, **kwargs)
    return invoke


class _ObservationProvider:
    """Transparent read-only bridge for the exact existing worker inbox."""
    def __init__(self, source, adapter): self._source, self._adapter = source, adapter

    def _call(self, callback, args, kwargs):
        # This callback is supplied by the native token loop, not external
        # evidence. Reenter ONLY its real same-host activity when the inbox
        # deliberately services it while waiting outside the neural scope.
        if kwargs.get("service_exact_context") is not None:
            callback_native = kwargs["service_exact_context"]
            def service():
                with self._adapter.domain_activity(): return callback_native()
            kwargs = {**kwargs, "service_exact_context": service}
        return _outside(callback)(*args, **kwargs)

    def __call__(self, *args, **kwargs): return self._call(self._source, args, kwargs)

    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        value = getattr(self._source, name)
        if not callable(value): return value
        @wraps(value)
        def call(*args, **kwargs): return self._call(value, args, kwargs)
        return call


def _call_in_host(adapter, method, args, kwargs):
    values = dict(kwargs)
    for name, value in tuple(values.items()):
        if name in _CALLBACKS and value is not None:
            if not callable(value): raise TypeError("native app callback must remain callable")
            values[name] = _outside(value)
        elif name == "tool_observation_provider" and value is not None:
            from .chat_tool_observation import ChatToolObservationInbox
            if type(value) is not ChatToolObservationInbox:
                raise UltraTemporalPause("Ultra app observation callbacks require their exact worker inbox ownership")
            values[name] = _ObservationProvider(value, adapter)
        elif callable(value):
            raise UltraTemporalPause("Ultra app command contains an undeclared callback boundary")
    with adapter.domain_activity(): result = method(*args, **values)
    if type(result) is GeneratorType: return _NativeActivityGenerator(adapter, result)
    return result


def native_activity_call(brain, method, /, *args, **kwargs):
    adapter = _adapter(brain)
    if adapter is None: return method(*args, **kwargs)
    from .brain import AdaptiveBrain
    name = getattr(method, "__name__", "")
    if (type(brain) is not AdaptiveBrain or name not in _COMMANDS or getattr(method, "__self__", None) is not brain
            or getattr(method, "__func__", None) is not getattr(AdaptiveBrain, name, None)):
        raise UltraTemporalPause("Ultra activity may wrap only its exact trusted native Brain command, not an extension or API provider")
    return _call_in_host(adapter, method, args, kwargs)


class _NativeActivityGenerator:
    """Only next/send/throw/close executes under mode; never the yield."""
    def __init__(self, adapter, source): self.adapter, self.source = adapter, source
    def __iter__(self): return self
    def __next__(self):
        with self.adapter.domain_activity(): return next(self.source)
    def send(self, value):
        with self.adapter.domain_activity(): return self.source.send(value)
    def throw(self, *args):
        with self.adapter.domain_activity(): return self.source.throw(*args)
    def close(self):
        with self.adapter.domain_activity(): return self.source.close()


__all__ = ["native_activity_call", "native_activity_scope", "native_module_activity_scope"]
