"""Exact native tool-head state and derived RoPE geometry for Ultra rollback.

These route registries/counters are typed native model state, not a generic
tensor bag. Positional caches remain rebuildable compute, not learned weights.
Ordinary tiers never install the explicit activity identity/lock here.
"""
from __future__ import annotations

import math
import threading

import torch

from . import model as native
from . import connected_regions as connected


_ROUTE_TYPES = (native.ToolRouteHead, connected.ConnectedToolRouteHead)
_ARGUMENT_TYPES = (native.ActionArgumentHead, connected.ConnectedArgumentHead)
TYPES = (*_ROUTE_TYPES, *_ARGUMENT_TYPES, connected.NativeRegion)
ACTIVITY_KEY = "_ultra_native_activity_key"
ACTIVITY_LOCK = "_ultra_native_activity_lock"
_COUNTS = {"training_steps", "internal_training_steps", "experience_updates", "grounded_steps"}
_ROUTE_FIELDS = {"route_keys": ("uint8", None), "route_features": ("float32", None),
    "training_steps": ("int64", ()), "internal_training_steps": ("int64", ()),
    "experience_updates": ("int64", ()), "experience_event_keys": ("uint8", None),
    "null_features": ("float32", None)}
_ARGUMENT_FIELDS = {"training_steps": ("int64", ()), "grounded_steps": ("int64", ()),
    "route_keys": ("uint8", None), "grounded_route_updates": ("int64", None)}
_REGION_FIELDS = {"liquid_state": ("float32", None)}
DTYPES = {"uint8": torch.uint8, "float32": torch.float32, "int64": torch.long}


def install(module, owner_id):
    if type(module) not in TYPES: return
    if ACTIVITY_KEY in module.__dict__ or ACTIVITY_LOCK in module.__dict__:
        raise ValueError("fresh Ultra tool state already belongs to an activity lifetime")
    module.__dict__[ACTIVITY_KEY] = owner_id
    module.__dict__[ACTIVITY_LOCK] = threading.RLock()


def fields(module):
    if type(module) in _ROUTE_TYPES: return _ROUTE_FIELDS
    if type(module) in _ARGUMENT_TYPES: return _ARGUMENT_FIELDS
    if type(module) is connected.NativeRegion: return _REGION_FIELDS
    raise TypeError("unknown native tool-head state")


def configuration(module):
    if type(module) in _ROUTE_TYPES:
        return {"type": type(module).__name__, "featureWidth": module.feature_width,
            "latentWidth": module.latent_width, "stateWidth": module.internal_query.in_features}
    if type(module) in _ARGUMENT_TYPES:
        return {"type": type(module).__name__, "dimensions": module.dimensions,
            "tokenCount": module.token_count, "outputCount": module.output_count}
    if type(module) is connected.NativeRegion:
        return {"type": "NativeRegion", "regionId": module.identity.region_id,
            "parentId": module.identity.parent_id, "generationSha256": module.identity.generation_sha256,
            "ideaWidth": module.config.idea_dim}
    raise TypeError("unknown native tool-head state")


def validate(module, *, values=False):
    declared = fields(module)
    if (set(module._buffers) != set(declared) or module._non_persistent_buffers_set
            or not isinstance(module.__dict__.get(ACTIVITY_KEY), str) or ACTIVITY_LOCK not in module.__dict__):
        raise ValueError("Ultra tool-head retained state lacks its exact field/ownership closure")
    for name, (dtype, shape) in declared.items():
        value = module._buffers[name]
        if (type(value) is not torch.Tensor or value.dtype != DTYPES[dtype] or value.layout != torch.strided
                or value.requires_grad or value.grad_fn is not None or not value.is_contiguous()
                or value.storage_offset() != 0 or value.untyped_storage().nbytes() != value.numel() * value.element_size()
                or (shape is not None and tuple(value.shape) != shape)):
            raise ValueError("Ultra tool-head retained buffer type/layout differs: " + name)
        if values:
            data = value.reshape(-1)
            for start in range(0, data.numel(), 4096):
                part = data[start:start + 4096]
                if dtype == "float32" and not bool(torch.isfinite(part).all()):
                    raise ValueError("Ultra tool-head feature state is nonfinite")
                if (name in _COUNTS or name == "grounded_route_updates") and bool((part < 0).any()):
                    raise ValueError("Ultra tool-head event counters cannot be negative")
    if type(module) is connected.NativeRegion:
        if module.liquid_state.shape != (1, module.config.idea_dim):
            raise ValueError("connected retained liquid activity has another exact parent geometry")
        return
    keys = module.route_keys
    if keys.ndim != 2 or keys.shape[1] != 32:
        raise ValueError("Ultra typed route identity rows need exactly32bytes")
    if type(module) in _ROUTE_TYPES:
        if (module.route_features.shape != (keys.shape[0], module.feature_width)
                or module.experience_event_keys.ndim != 2 or module.experience_event_keys.shape[1] != 32
                or module.null_features.shape != (module.feature_width,)):
            raise ValueError("Ultra tool route feature/event row geometry differs")
    elif module.grounded_route_updates.shape != (keys.shape[0],):
        raise ValueError("Ultra grounded route counters no longer match identity rows")


def derived_metadata(module, name, value):
    """Exact overwritten forward readouts, never retained cursor authority.

    This is not accepted working activity: it is a detached view of the most
    recent forward output, overwritten before the alignment objective uses it.
    It never supplies a future token/cursor/recall state or a learned authority.
    Pending/accepted cortical activity has its separate typed owner protocol;
    the public latest hidden output is not an additional learned tensor.
    """
    if type(module) in (native.OmniDecoder, connected.ConnectedOmniDecoder) and name == "last_generation_neural_state":
        width = module.config.d_model
        if (type(width) is not int or width < 1 or type(value) is not torch.Tensor
                or value.layout != torch.strided or value.ndim != 2 or value.shape[0] < 1 or value.shape[1] != width
                or value.dtype not in (torch.float32, torch.float64) or value.requires_grad or value.grad_fn is not None):
            raise ValueError("native latest hidden readout is not its exact detached derived output")
        # Metadata inspection/final CAS must not launch an unadmitted device
        # readback. Runtime operators own numerical validation; this field is
        # never serialized as learned state or substituted for a live cursor.
        return True
    if type(module) is not connected.ConnectedOmniDecoder or name != "last_region_activity":
        return False
    if type(value) is not tuple or len(value) not in (0, len(module.widths)):
        raise ValueError("connected derived alignment readout closure differs")
    for width, tensor in zip(module.widths, value):
        if (type(tensor) is not torch.Tensor or tensor.ndim != 2 or tensor.shape[-1] != width or
                not tensor.is_floating_point() or tensor.requires_grad or tensor.grad_fn is not None):
            raise ValueError("connected alignment readout is not its exact derived forward view")
    return True


def rope_configuration(module):
    if type(module) is not native.RotaryEmbedding:
        raise TypeError("derived rotary cache requires the exact native owner")
    names = {"inverse_frequency", "cos", "sin"}
    if (set(module._buffers) != names or module._non_persistent_buffers_set != names
            or type(module.head_dim) is not int or module.head_dim < 1
            or type(module.max_seq_len) is not int or module.max_seq_len < 1
            or type(module.max_cached_tokens) is not int or module.max_cached_tokens < 1
            or not math.isfinite(module.base) or module.base <= 0):
        raise ValueError("derived rotary cache configuration differs")
    width = (module.head_dim + 1) // 2
    if module.inverse_frequency.shape != (width,) or module.cos.ndim != 2 or module.cos.shape[1] != width or module.sin.shape != module.cos.shape:
        raise ValueError("derived rotary cache geometry differs")
    if module.cos.shape[0] > min(module.max_seq_len, module.max_cached_tokens):
        raise ValueError("derived rotary cache exceeds its bounded native capacity")
    for value in module._buffers.values():
        if (type(value) is not torch.Tensor or value.dtype != torch.float32 or value.requires_grad or value.grad_fn is not None):
            raise ValueError("derived rotary state cannot be a learned floating master")
    return {"headDim": module.head_dim, "maxSeqLen": module.max_seq_len, "base": module.base,
        "maxCachedTokens": module.max_cached_tokens, "inverseVersion": module.inverse_frequency._version,
        "device": str(module.inverse_frequency.device)}


__all__ = ["TYPES", "fields", "configuration", "validate", "install", "rope_configuration", "derived_metadata"]
