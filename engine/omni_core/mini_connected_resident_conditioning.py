"""Project inherited resident cues without mixing unrelated region recency."""
from itertools import accumulate
import math

import torch

from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id


WORKING_SCOPE = "connectedMiniWorkingScope"


def require_scoped_resident_sources(brain):
    from .unlearning_fence import read_source_fence

    owners = getattr(brain, "_mini_connected_working_origin_ids", None)
    if (type(owners) is not tuple or not owners or any(not is_mini_connected_id(owner) for owner in owners)
            or any(type(item[WORKING_SCOPE]) is not dict or item[WORKING_SCOPE].get("sourceGraphId") not in owners
                for item in brain.workspace_items if WORKING_SCOPE in item)):
        raise ValueError("Connected Mini resident cue lost its verified source owners")
    policy = brain.resource_policy
    if (read_source_fence(brain.brain_id, policy=policy, marker=getattr(brain, "unlearningSourceFence", None)) is not None
            or any(read_source_fence(owner, policy=policy) is not None for owner in owners)):
        raise ValueError("Connected Mini active resident cues require grouped source exclusions")


def resident_working_vector(vectors, metadata, device):
    recent = torch.stack(vectors).to(device, dtype=torch.float32)
    salience = torch.tensor([max(0.01, float(item.get("salience", 0.5)))
        * (1.0 + 0.1 * math.log1p(int(item.get("rehearsals", 1)))) for item in metadata],
        dtype=torch.float32, device=device)
    recency = torch.linspace(0.55, 1.0, recent.shape[0], device=device)
    weights = salience * recency
    weights = weights / weights.sum()
    return torch.tanh((recent * weights[:, None]).sum(dim=0, keepdim=True))


def scoped_resident_working_vector(vectors, metadata, widths):
    if (type(widths) is not tuple or len(widths) < 2 or any(type(width) is not int or width <= 0 for width in widths)
            or not vectors or len(vectors) != len(metadata)):
        raise ValueError("Connected Mini working scope requires its exact controller geometry")
    offsets = (0, *accumulate(widths))
    count, total = len(widths), offsets[-1]
    scopes, boundaries = [], {0, count}
    for vector, item in zip(vectors, metadata, strict=True):
        if (not isinstance(vector, torch.Tensor) or vector.shape != (total,) or vector.device.type != "cpu"
                or vector.dtype is not torch.float32 or type(item) is not dict):
            raise ValueError("Connected Mini working scope lost its original resident row")
        if WORKING_SCOPE not in item:
            scopes.append((0, count))
            continue
        scope = item[WORKING_SCOPE]
        if (type(scope) is not dict or scope.keys() != {"firstRegion", "regionCount", "sourceGraphId", "sourceRootSha256"}
                or not is_mini_connected_id(scope["sourceGraphId"]) or not is_mini_connected_digest(scope["sourceRootSha256"])
                or type(scope["firstRegion"]) is not int or type(scope["regionCount"]) is not int):
            raise ValueError("Connected Mini resident cue has no verified saved region scope")
        first, stop = scope["firstRegion"], scope["firstRegion"] + scope["regionCount"]
        if not 0 <= first < stop <= count:
            raise ValueError("Connected Mini resident cue is outside its retained region scope")
        scopes.append((first, stop))
        boundaries.update((first, stop))
    result = torch.zeros((1, total), dtype=torch.float32)
    edges = sorted(boundaries)
    for first, stop in zip(edges, edges[1:]):
        indices = [index for index, (left, right) in enumerate(scopes) if left <= first and stop <= right]
        if indices:
            left, right = offsets[first], offsets[stop]
            # Use the actual stock positional/salience law on just the rows
            # which could have contributed in this region. Their saved order
            # is preserved even when later local cues overlap inherited ones.
            result[:, left:right] = resident_working_vector([vectors[index][left:right] for index in indices],
                [metadata[index] for index in indices], result.device)
    return result
