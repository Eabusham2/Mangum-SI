"""Actual MPS packed26 recurrence over the existing native STDP blocks.

Canonical local STDP publication remains explicitly CPU/integer authority.
The live recurrent matrix product does not copy neural activity to the CPU or
construct another model/weight owner. The caller holds its exact STDP operation
and every immutable block is read by the same real packed26 MPS shaders.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .sparse_router_state import parse_block_key, block_layer, BLOCK_ROWS, BLOCK_COLUMNS
from .ultra_device_activity import require_device_activity
from .ultra_device_projection import project


class _Projection:
    def __init__(self, source):
        self.source, self.resources, self.capability = source, source.resources, object()

    def _require_capability(self, capability):
        if capability is not self.capability or not self.source._busy or self.source._closed:
            raise RuntimeError("native device recurrence requires its exact active STDP owner operation")

    def _release_lease(self, lease, *, capability):
        self._require_capability(capability)
        from .ultra_spiking import _Retired
        self.source._retired.append(_Retired(lease))
        self.source._cleanup(False)


def recurrent(owner, inputs):
    from .ultra_spiking import UltraSTDPSynapses, _Retired
    if type(owner) is not UltraSTDPSynapses or not owner._busy:
        raise TypeError("device recurrence requires its exact admitted native learned owner")
    require_device_activity(owner.resources)
    index_lease = owner.resources.acquire(8192 + len(owner._blocks) * 256, "Ultra recurrent stable block index/device views")
    try:
        vector = inputs.detach().reshape(1, -1)
        if not bool(torch.isfinite(vector).all().item()): raise ValueError("Ultra recurrence needs finite activity")
        output = torch.zeros((1, owner.post_neurons), dtype=inputs.dtype, device=inputs.device)
        view = _Projection(owner)
        for key in sorted(owner._blocks, key=lambda name: (*parse_block_key(name), block_layer(name))):
            row, column = parse_block_key(key)
            matrix = owner._blocks[key].matrix
            snapshot = SimpleNamespace(matrix=matrix, bias=None, scale=1.)
            source = vector[:, column * BLOCK_COLUMNS:column * BLOCK_COLUMNS + matrix.columns]
            outgoing = project(view, source, snapshot, transpose=False, use_bias=False, capability=view.capability)
            output[:, row * BLOCK_ROWS:row * BLOCK_ROWS + matrix.rows].add_(outgoing)
        if not bool(torch.isfinite(output).all().item()): raise ValueError("Ultra recurrence overflowed activity dtype")
        return output.reshape(-1)
    finally:
        owner._retired.append(_Retired(index_lease)); owner._cleanup(False)


__all__ = ["recurrent"]
