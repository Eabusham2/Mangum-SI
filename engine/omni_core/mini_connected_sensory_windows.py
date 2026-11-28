"""Bind actual media readout in each original, independently scoped Mini region."""
import torch
from torch.nn import functional as F


def mini_sensory_window_binding(brain, modality, position_prefix, *, optional=False):
    mount = brain._mini_connected_mount
    mount.require_owner()
    cortex = brain._mini_connected_cortex
    regions = tuple(cortex._require())
    memories = tuple(brain.memory.iter_memories())
    if (mount.retiring or brain.brain_id.startswith("sidechat-") or len(regions) < 2
            or len(regions) != len(memories)
            or tuple(region.identity.region_id for region in regions) != tuple(scope for scope, _ in memories)):
        raise ValueError("Connected Mini native media needs its original live regional owner")
    if modality not in ("image", "audio", "video"):
        raise ValueError("Unsupported original Mini sensory modality")
    if any(not (region.config.image_enabled or region.config.vision_enabled) if modality == "image"
            else not getattr(region.config, modality + "_enabled") for region in regions):
        if optional:
            return None, ()
        raise ValueError("Connected Mini native media requires all original enabled perception regions")

    def bind(embedding, index):
        pieces = []
        for region, (_, memory), part in zip(regions, memories, embedding.split(cortex.widths, -1), strict=True):
            vector = region.memory_bridge.transpose_projection(part)[0].detach().cpu().float()
            if (tuple(vector.shape) != (memory.space.dimensions,) or not bool(torch.isfinite(vector).all())
                    or float(vector.norm()) <= 1e-8):
                raise ValueError("Connected Mini native media returned no complete original regional cue")
            position = memory.space.symbol(position_prefix + str(index))
            pieces.append(memory.space.permute(memory.space.bind(F.normalize(vector, dim=0), position), index + 1))
        return torch.cat(pieces)

    modules = tuple(module for region in regions for module in (region.modalities, region.memory_bridge)
                    if isinstance(module, torch.nn.Module))
    return bind, modules
