"""Bounded online EWC for Basic's small floating fast banks only.

These tensors are optimizer evidence, not an alternate decoder/master weight.
Each bank decides which observed targets may contribute and publishes both its
weights and the resulting evidence in its existing native transaction.
"""
from base64 import b64decode, b64encode
from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch


FIELD = "protection"
_DISCOUNT = 0.99
_STRENGTH = 8.0
_MAX_IMPORTANCE = 1.0


@dataclass(frozen=True)
class Protection:
    reference: tuple[torch.Tensor, ...]
    importance: tuple[torch.Tensor, ...]


def outer_diagonal(error, features):
    """Mean squared *per-example* linear-weight gradients, with no outer stack."""
    error = error.reshape(-1, error.shape[-1])
    features = features.reshape(-1, features.shape[-1])
    return (error.square().T @ features.square()) / len(error)


def shrinkage(prior, index):
    if prior is None:
        return 0
    mass = _STRENGTH * prior.importance[index]
    return mass / (1 + mass)


def protect(proposal, prior, index):
    """Proximal correction for ½ λ Σ Fᵢ(θᵢ-referenceᵢ)² after the stock step."""
    if prior is None:
        return proposal
    return proposal + (prior.reference[index] - proposal) * shrinkage(prior, index)


@torch.no_grad()
def consolidate(prior, accepted, diagonal):
    """Combine two diagonal quadratics; keep untouched banks anchored as-is."""
    references, importance = [], []
    for index, weight in enumerate(accepted):
        if not bool(torch.isfinite(weight).all()):
            return None
        measured = diagonal[index] if index < len(diagonal) else None
        if measured is None:
            references.append(weight.clone() if prior is None else prior.reference[index])
            importance.append(torch.zeros_like(weight) if prior is None else prior.importance[index])
            continue
        if not bool(torch.isfinite(measured).all()):
            return None
        measured = measured.clamp(0, _MAX_IMPORTANCE)
        if prior is None:
            references.append(weight.clone())
            importance.append(measured)
            continue
        old = _DISCOUNT * prior.importance[index]
        total = old + measured
        # Weighted mean of the two reference points, not a wholesale move
        # to the latest weights. Zero-importance coordinates remain plastic.
        blend = measured / total.clamp_min(torch.finfo(weight.dtype).tiny)
        reference = torch.where(total > 0,
            prior.reference[index] + blend * (weight - prior.reference[index]), weight)
        # Numerical interpolation can round one ulp beyond either endpoint.
        reference = reference.clamp(torch.minimum(weight, prior.reference[index]),
                                    torch.maximum(weight, prior.reference[index]))
        references.append(reference)
        importance.append(total.clamp_max(_MAX_IMPORTANCE))
    return Protection(tuple(references), tuple(importance))


def _encode(tensors):
    flat = torch.cat([tensor.detach().reshape(-1) for tensor in tensors])
    return b64encode(flat.numpy().astype("<f4", copy=False).tobytes()).decode("ascii")


def encode(prior):
    return {"version": 1, "reference": _encode(prior.reference), "importance": _encode(prior.importance)}


def decode(record, shapes, *, limit):
    if (type(record) is not dict or set(record) != {"version", "reference", "importance"}
            or type(record["version"]) is not int or record["version"] != 1):
        return None
    sizes = tuple(map(math.prod, shapes))
    size = 4 * sum(sizes)
    length = 4 * ((size + 2) // 3)

    def read(key, lower, upper):
        value = record[key]
        if type(value) is not str or len(value) != length:
            return None
        try:
            raw = bytearray(b64decode(value, validate=True))
        except ValueError:
            return None
        if len(raw) != size or b64encode(raw).decode("ascii") != value:
            return None
        flat = torch.frombuffer(raw, dtype=torch.float32)
        if not bool(((flat >= lower) & (flat <= upper)).all()):
            return None
        return tuple(part.reshape(shape) for part, shape in zip(flat.split(sizes), shapes))

    reference = read("reference", -limit, limit)
    importance = read("importance", 0, _MAX_IMPORTANCE)
    return None if reference is None or importance is None else Protection(reference, importance)


def working_ram(shapes):
    """Extra bounded admission: evidence, anchor math and old/new wire buffers."""
    return 16 * 4 * sum(map(math.prod, shapes))


def reserve_restore(brain, record, fence, shapes):
    if type(record) is dict and FIELD in record and "fence" in record and record["fence"] == fence:
        return brain.resource_policy.reserve_ram(working_ram(shapes), "Basic fast-weight protection restore")
    return nullcontext()
