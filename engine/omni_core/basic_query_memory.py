"""Small Basic-only query adapters; no base-weight or KV mutation.

The online objective predicts the next projected value from the causal,
frozen K/V prefix. This is a bounded query-only TTT variant, not an imported
TTT-Layer checkpoint or the original language-model loss from qTTT.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import math
import struct

import torch
from torch.nn import functional as F


WIDTH, RANK, WINDOW = 8, 4, 16
FIELD = "basic_query_memory"
_OWNER = "_basic_query_memory"
_SCOPE = ContextVar("omni_basic_query_memory", default=None)


@dataclass(frozen=True)
class Factors:
    down: tuple
    up: tuple


def initial():
    return Factors(tuple(float(row == i) for row in range(RANK) for i in range(WIDTH)), (0.,) * (WIDTH * RANK))


def _tensors(factors, device):
    return (torch.tensor(factors.down, dtype=torch.float32, device=device).reshape(RANK, WIDTH),
            torch.tensor(factors.up, dtype=torch.float32, device=device).reshape(WIDTH, RANK))


def fit(parent, key, value):
    if key.shape[-2] < 3 or key.shape[-1] < WIDTH:
        return None
    with torch.inference_mode(False), torch.enable_grad():
        k = key[..., :WIDTH].detach().float().clone()
        v = value[..., :WIDTH].detach().float().clone()
        a, b = (tensor.requires_grad_() for tensor in _tensors(parent, key.device))
        previous = k[..., :-1, :]
        q = previous + F.linear(F.linear(previous, a), b)
        scores = (q @ previous.transpose(-1, -2)) / math.sqrt(WIDTH)
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=k.device).tril()
        prediction = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v[..., :-1, :]
        loss = F.mse_loss(prediction, v[..., 1:, :])
        gradients = torch.autograd.grad(loss, (a, b))
        updates = [(parameter - .0625 * grad.clamp(-1, 1)).detach().clamp(-2, 2)
                   for parameter, grad in zip((a, b), gradients)]
        if not all(bool(torch.isfinite(result).all()) for result in updates):
            return None
        return Factors(*(tuple(result.reshape(-1).tolist()) for result in updates))


def _window(source, start, end, device):
    if isinstance(source, torch.Tensor):
        return source[..., start:end, :]
    return source.read(start, end, device)


def adapt(query, key, value, offset, durable, *, trainer=fit):
    """Derive fast factors from exactly the preceding block, not batch shape.

    Full, tiled, cached and resumed calls use the same available prefix for a
    given absolute position. The adapter never writes to source tensors.
    """
    if query.shape[-1] < WIDTH:
        return query
    parent = durable or initial()
    result = None
    length = query.shape[-2]
    at = 0
    while at < length:
        position = offset + at
        boundary = position // WINDOW * WINDOW
        end = min(length, at + WINDOW - (position - boundary))
        factors = parent
        if boundary >= WINDOW:
            factors = trainer(parent, _window(key, boundary - WINDOW, boundary, query.device),
                              _window(value, boundary - WINDOW, boundary, query.device)) or parent
        if any(factors.up):
            if result is None:
                result = query.clone()
            a, b = _tensors(factors, query.device)
            original = query[..., at:end, :WIDTH]
            delta = F.linear(F.linear(original.float(), a), b)
            result[..., at:end, :WIDTH] = original + delta.to(original.dtype)
        at = end
    return query if result is None else result


def pack(factors, fence):
    return {"version": 1, "fence": fence, "down": list(factors.down), "up": list(factors.up)}


def unpack(record, fence):
    if (type(record) is not dict or set(record) != {"version", "fence", "down", "up"}
            or type(record["version"]) is not int or record["version"] != 1 or record["fence"] != fence):
        return None
    arrays = record["down"], record["up"]
    if any(type(row) is not list or len(row) != WIDTH * RANK or any(
            type(v) not in (float, int) or not -2 <= v <= 2 for v in row) for row in arrays):
        return None
    return Factors(*(tuple(row) for row in arrays))


def _fence(brain):
    marker = getattr(brain, "unlearningSourceFence", None)
    return f"{marker['revision']}:{marker['selectionSha256']}" if marker is not None else None


def _durable(brain):
    return unpack(getattr(brain, _OWNER, None), _fence(brain))


def metadata(brain):
    factors = _durable(brain)
    return {} if factors is None else {FIELD: pack(factors, _fence(brain))}


def restore(brain, record):
    factors = unpack(record, _fence(brain))
    if factors is not None:
        setattr(brain, _OWNER, pack(factors, _fence(brain)))


@dataclass
class _Run:
    brain: object
    targets: frozenset
    durable: Factors | None
    replay: bool
    signature: str | None
    candidate: Factors | None = None
    last_fit: tuple | None = None

    def fast_fit(self, parent, key, value):
        # The same preceding block serves successive decode tokens. Reuse a
        # fit only for identical projected bytes, not an address or cursor.
        digest = hashlib.sha256()
        for source in (key, value):
            view = source[..., :WIDTH].detach().contiguous()
            digest.update(repr((tuple(view.shape), view.dtype)).encode("ascii"))
            digest.update(view.view(torch.uint8).numpy())
        identity = parent, digest.digest()
        cached = self.last_fit
        if cached is not None and cached[0] == identity:
            return cached[1]
        factors = fit(parent, key, value)
        # The memo is only a hint. Another private lane can replace it;
        # never reread it to obtain this call's factors.
        self.last_fit = identity, factors
        return factors


@contextmanager
def scope(brain, *, replay=False):
    from .model import OmniDecoder
    targets = frozenset(id(module.blocks[-1].attention) for module in brain.decoder.modules()
                        if type(module) is OmniDecoder and len(module.blocks))
    base = _durable(brain)
    signature = hashlib.sha256(struct.pack("<64f", *base.down, *base.up)).hexdigest() if base is not None else None
    run = _Run(brain, targets, base, replay, signature)
    activation = _SCOPE.set(run)
    try:
        yield run
    finally:
        _SCOPE.reset(activation)


def generation_binding():
    run = _SCOPE.get()
    return None if run is None or run.replay else ("basic-query-memory-v1", run.signature)


def attention_queries(owner, query, key, value, offset):
    run = _SCOPE.get()
    if (run is None or id(owner) not in run.targets or query.device.type != "cpu"
            or query.shape[-1] < WIDTH):
        return query
    if run.replay:
        if run.candidate is None and int(key.shape[-2]) >= 3:
            with run.brain.resource_policy.reserve_ram(
                    4096 + query.shape[0] * query.shape[1] * (4096 + WINDOW * int(query.shape[-1]) * 8),
                                                        "Basic query adapter replay"):
                end = int(key.shape[-2])
                start = max(0, end - WINDOW)
                run.candidate = fit(run.durable or initial(), _window(key, start, end, query.device),
                                    _window(value, start, end, query.device))
        return query
    if offset + query.shape[-2] <= WINDOW and run.durable is None:
        return query
    with run.brain.resource_policy.reserve_ram(4096 + query.numel() * query.element_size()
            + query.shape[0] * query.shape[1] * (4096 + WINDOW * int(query.shape[-1]) * 8),
            "Basic test-time query memory"):
        return adapt(query, key, value, offset, run.durable, trainer=run.fast_fit)


def commit_replay(brain, run):
    if run.candidate is not None:
        setattr(brain, _OWNER, pack(run.candidate, _fence(brain)))
