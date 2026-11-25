"""Torch-free geometry consumed by the actual Ultra regional-head constructor.

The features are activity, not extra connection states. Existing modality
encoders supply their real lower-level channels and coordinates; no external
model, pretrained pack, or hand-assigned semantic neuron is introduced.
"""
from __future__ import annotations


def regional_head_layout(idea_dim, modality_channels, action_kinds):
    for name, value in (("idea_dim", idea_dim), ("modality_channels", modality_channels), ("action_kinds", action_kinds)):
        if type(value) is not int or not 1 <= value <= (1 << 31) - 1:
            raise ValueError("Ultra regional " + name + " must be a positive exact bounded integer")
    result = []
    def linear(name, inputs, outputs, *, zero=False):
        result.append({"name": name, "constructor": "PackedAdaptiveBitLinear", "inputFeatures": inputs,
            "outputFeatures": outputs, "biasColumns": outputs, "repeat": 1, "initialLevel": 0 if zero else None})
    for name in ("vision", "image", "audio", "video"):
        channels = modality_channels * (2 if name == "vision" else 1)
        linear(name + "_spatial", channels + 4, idea_dim)
        linear(name + "_salience", channels + 4, 1)
    linear("spatial_input", 5, idea_dim)
    linear("concept_feedback", 2 * idea_dim, idea_dim, zero=True)
    linear("sensory_prediction", idea_dim, idea_dim)
    linear("transition", 3 * idea_dim + 2, idea_dim, zero=True)
    linear("spatial_transition", 3 * idea_dim + 2, 4, zero=True)
    linear("action_gate", idea_dim, action_kinds, zero=True)
    return tuple(result)


__all__ = ["regional_head_layout"]
