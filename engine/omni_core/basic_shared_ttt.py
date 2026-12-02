"""A shared, Basic-only fast-weight bank over real decoder activations.

Reads are frozen for one chat invocation. During admitted chat replay all
layers contribute associative writes against one beforeimage; the window's
native next-token logits provide a second objective. None of these gradients
enter the ternary decoder or its existing learning step.
"""
from base64 import b64decode, b64encode
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import math

import torch
from torch.nn import functional as F


FIELD = "basic_shared_ttt"
OWNER = "_basic_shared_ttt"
WIDTH, HIDDEN, LITERALS, TILE = 8, 16, 256, 16
SHAPES = ((WIDTH, WIDTH), (HIDDEN, WIDTH), (WIDTH, HIDDEN), (LITERALS, WIDTH))
ATTENTION_GAIN, LOGIT_GAIN, LOGIT_LIMIT = 0.125, 0.25, 0.5
_READ = ContextVar("basic_shared_ttt_read", default=None)
_REPLAY = ContextVar("basic_shared_ttt_replay", default=None)
_CAPTURE = ContextVar("basic_shared_ttt_capture", default=None)


@dataclass(frozen=True)
class SharedWeights:
    weights: tuple
    velocity: tuple
    gates: torch.Tensor
    surprise: float = math.log(LITERALS)
    revision: int = 0

    @classmethod
    def empty(cls):
        weights = tuple(torch.zeros(shape, dtype=torch.float32) for shape in SHAPES)
        weights[1][:WIDTH].copy_(0.5 * torch.eye(WIDTH))
        weights[1][WIDTH:].copy_(-0.5 * torch.eye(WIDTH))
        return cls(weights, tuple(torch.zeros_like(weight) for weight in weights),
                   torch.tensor([-0.6, 0.35, -2.5], dtype=torch.float32))


def _features(x):
    x = x[..., :WIDTH].detach().float()
    if x.shape[-1] < WIDTH:
        x = F.pad(x, (0, WIDTH - x.shape[-1]))
    return F.normalize(x, dim=-1, eps=1e-5)


def _forward(weights, feature):
    linear, down, up, _ = weights
    hidden = F.linear(feature, down)
    inner = F.gelu(hidden)
    return F.linear(feature, linear) + F.linear(inner, up), hidden, inner


def _back(weights, feature, hidden, inner, error):
    # Analytical adjoints keep the native packed backward journal and its
    # saved-tensor hooks entirely separate from this small online learner.
    derivative = 0.5 * (1 + torch.erf(hidden / math.sqrt(2))) + (
        hidden * torch.exp(-0.5 * hidden.square()) / math.sqrt(2 * math.pi))
    return error.T @ feature, ((error @ weights[2]) * derivative).T @ feature, error.T @ inner


def read_latent(state, query):
    return _forward(state.weights, _features(query))[0]


def _raw_scores(weights, x, latent):
    return LOGIT_GAIN * F.linear(x + latent, weights[3])


def read_scores(state, features):
    x = _features(features)
    return _raw_scores(state.weights, x, _forward(state.weights, x)[0]).clamp(-LOGIT_LIMIT, LOGIT_LIMIT)


def _token_gradient(weights, x, base, targets, offset):
    latent, hidden, inner = _forward(weights, x)
    raw = _raw_scores(weights, x, latent)
    final = base.clone()
    final[:, offset:offset + LITERALS] += raw.clamp(-LOGIT_LIMIT, LOGIT_LIMIT)
    loss = float(F.cross_entropy(final, targets))
    error = torch.softmax(final, dim=-1)
    error[torch.arange(len(targets)), targets] -= 1
    error = error[:, offset:offset + LITERALS] * (LOGIT_GAIN / len(targets))
    error *= raw.abs() < LOGIT_LIMIT
    return (*_back(weights, x, hidden, inner, error @ weights[3]), error.T @ (x + latent)), loss


class WriteBatch:
    def __init__(self, before):
        self.before = before
        self.associative = [torch.zeros_like(weight) for weight in before.weights[:3]]
        self.layers = 0

    @torch.no_grad()
    def add_layer(self, key, value):
        # Each layer differentiates the exact same chunk-start bank, not
        # a fresh per-layer copy or a state modified by a previous layer.
        x, target = _features(key), _features(value)
        predicted, hidden, inner = _forward(self.before.weights, x)
        for total, grad in zip(self.associative,
                _back(self.before.weights, x, hidden, inner, (predicted - target) / len(x))):
            total.add_(grad)
        self.layers += 1

    @torch.no_grad()
    def finish(self, hidden, base_logits, targets, offset=0):
        if not self.layers or not targets.numel():
            return self.before
        before = self.before
        x = _features(hidden)
        logits = base_logits.detach().float()
        # A held-out causal position can tune the write gates. It is not
        # included in the supervised update used for that gate comparison.
        split = max(1, len(targets) * 3 // 4)
        gradients, loss = _token_gradient(before.weights, x[:split], logits[:split], targets[:split], offset)
        gradients = tuple((g + (0.5 / self.layers) * self.associative[i]).clamp(-0.5, 0.5)
                          if i < 3 else g.clamp(-0.5, 0.5) for i, g in enumerate(gradients))
        if not math.isfinite(loss) or not all(torch.isfinite(g).all() for g in gradients):
            return before
        level = min(2.0, max(-2.0, math.log(max(loss, 1e-3) / max(before.surprise, 1e-3))))
        probability = (before.gates + torch.tensor([level, level * 0.25, -level])).sigmoid()
        slopes = torch.tensor([0.30, 0.92, 0.01])
        step, momentum, decay = probability * slopes
        velocity = tuple(momentum * v - step * gradient for v, gradient in zip(before.velocity, gradients))
        proposal = tuple((1 - decay) * w + v for w, v in zip(before.weights, velocity))
        weights = tuple(w.clamp(-4, 4) for w in proposal)
        gates = before.gates
        if split < len(targets):
            heldout, _ = _token_gradient(weights, x[split:], logits[split:], targets[split:], offset)
            derivative = torch.zeros_like(gates)
            for g, raw, incoming, v, w in zip(heldout, proposal, gradients, before.velocity, before.weights):
                g = g * (raw.abs() < 4)
                derivative += torch.stack((-(g * incoming).sum(), (g * v).sum(), -(g * w).sum()))
            derivative *= slopes * probability * (1 - probability)
            if torch.isfinite(derivative).all():
                gates = (gates - 0.4 * derivative.clamp(-0.25, 0.25)).clamp(-6, 6)
        return SharedWeights(weights, velocity, gates, 0.95 * before.surprise + 0.05 * min(loss, 64),
                             before.revision + 1)


def _fence(brain):
    from .basic_query_memory import _fence as source_fence
    return source_fence(brain)


def encode_state(state, fence):
    values = torch.cat([tensor.detach().reshape(-1) for tensor in (*state.weights, *state.velocity, state.gates)])
    return {"version": 1, "fence": fence, "revision": state.revision, "surprise": state.surprise,
            "values": b64encode(values.numpy().tobytes()).decode("ascii")}


def decode_state(record, fence):
    if (type(record) is not dict or record.get("version") != 1 or record.get("fence") != fence
            or type(record.get("revision")) is not int or not 0 < record["revision"] < (1 << 53)
            or type(record.get("surprise")) not in (int, float) or not 0 < record["surprise"] <= 64):
        return None
    shapes = (*SHAPES, *SHAPES, (3,))
    sizes = tuple(map(math.prod, shapes))
    count = 4 * sum(sizes)
    values = record.get("values")
    if type(values) is not str or len(values) != 4 * ((count + 2) // 3):
        return None
    try:
        raw = bytearray(b64decode(values, validate=True))
    except ValueError:
        return None
    if len(raw) != count:
        return None
    views = torch.frombuffer(raw, dtype=torch.float32).split(sizes)
    if not all(bool((value.abs() <= (6 if i == 8 else 4)).all()) for i, value in enumerate(views)):
        return None
    tensors = tuple(value.reshape(shape) for value, shape in zip(views, shapes))
    return SharedWeights(tensors[:4], tensors[4:8], tensors[8], float(record["surprise"]), record["revision"])


def metadata(brain):
    record = getattr(brain, OWNER, None)
    return {FIELD: record} if record is not None and record["fence"] == _fence(brain) else {}


def restore(brain, record):
    if decode_state(record, _fence(brain)) is not None:
        setattr(brain, OWNER, record)


def _targets(brain):
    from .model import CausalSelfAttention
    return frozenset(id(module) for module in brain.decoder.modules() if type(module) is CausalSelfAttention)


@contextmanager
def chat_scope(brain):
    record = getattr(brain, OWNER, None)
    token = _READ.set(None)
    try:
        fence = _fence(brain)
        if record is None or record["fence"] != fence:
            yield
            return
        with brain.resource_policy.reserve_ram(256 * 1024, "Basic shared fast-weight read workspace"):
            state = decode_state(record, fence)
            if state is not None:
                digest = hashlib.sha256(record["values"].encode("ascii")).hexdigest()
                _READ.set((brain, _targets(brain), state, digest))
            yield
    finally:
        _READ.reset(token)


def generation_binding(brain):
    run = _READ.get()
    return None if run is None or run[0] is not brain else ("basic-shared-ttt-v1", run[3])


@dataclass
class _Replay:
    brain: object
    targets: frozenset
    state: SharedWeights
    fence: str | None
    before_revision: int


@contextmanager
def replay_scope(brain, *, fresh):
    if not fresh or not brain.config.online_learning:
        yield None
        return
    with brain.resource_policy.reserve_ram(512 * 1024, "Basic shared fast-weight replay"):
        fence = _fence(brain)
        state = decode_state(getattr(brain, OWNER, None), fence) or SharedWeights.empty()
        run = _Replay(brain, _targets(brain), state, fence, state.revision)
        token = _REPLAY.set(run)
        try:
            yield run
        finally:
            _REPLAY.reset(token)


def commit_replay(brain, run):
    if run is not None and run.brain is brain and run.state.revision > run.before_revision and _fence(brain) == run.fence:
        setattr(brain, OWNER, encode_state(run.state, run.fence))


@contextmanager
def capture_window(brain):
    run = _REPLAY.get()
    if run is None or run.brain is not brain:
        yield None
        return
    batch = WriteBatch(run.state)
    token = _CAPTURE.set((run, batch))
    try:
        yield batch
    finally:
        _CAPTURE.reset(token)


def finish_window(brain, batch, decoded, ids):
    run = _REPLAY.get()
    if batch is None or run is None or run.brain is not brain or ids.shape[1] < 2:
        return
    offset = brain.tokenizer.byte_offset
    # Fixed-size samples from across the complete causal window. The stock
    # optimizer still trains its full source; this new state stays bounded.
    stride = max(1, (int(ids.shape[1]) + TILE - 2) // TILE)
    labels = ids[:, 1::stride].detach().reshape(-1)
    valid = (labels >= offset) & (labels < offset + LITERALS)
    if not bool(valid.any()):
        return
    width = decoded["logits"].shape[-1]
    hidden = decoded["hidden"][:, :-1:stride, :WIDTH].detach()
    features = hidden.reshape(-1, hidden.shape[-1])[valid]
    logits = decoded["logits"][:, :-1:stride].detach().reshape(-1, width)[valid]
    run.state = batch.finish(features, logits, labels[valid], offset)


def attention(owner, query, key, value, attended):
    capture = _CAPTURE.get()
    if (capture is not None and id(owner) in capture[0].targets and isinstance(key, torch.Tensor)
            and isinstance(value, torch.Tensor) and key.device.type == "cpu"):
        stride = max(1, (int(key.shape[-2]) + TILE - 1) // TILE)
        keys = key[:, 0, ::stride, :WIDTH].detach()
        values = value[:, 0, ::stride, :WIDTH].detach()
        capture[1].add_layer(keys.reshape(-1, keys.shape[-1]), values.reshape(-1, values.shape[-1]))
    read = _READ.get()
    if (read is None or id(owner) not in read[1] or query.device.type != "cpu"
            or torch.is_grad_enabled() or owner.training):
        return attended
    width = min(WIDTH, query.shape[-1])
    for sample in range(query.shape[0]):
        for head in range(0, query.shape[1], 8):
            for start in range(0, query.shape[-2], TILE):
                region = (sample, slice(head, head + 8), slice(start, start + TILE), slice(0, width))
                delta = read_latent(read[2], query[region])[..., :width].clamp(-1, 1)
                attended[region].add_((ATTENTION_GAIN * delta).to(attended.dtype))
    return attended


def read_logits(owner, hidden, logits):
    run = _READ.get()
    if run is None or owner is not run[0].decoder:
        return logits
    if hidden is None:
        hidden = getattr(owner, "last_generation_neural_state", None)
    if not isinstance(hidden, torch.Tensor) or hidden.device.type != "cpu":
        return logits
    offset = run[0].tokenizer.byte_offset
    if logits.shape[-1] < offset + LITERALS:
        return logits
    result = logits.clone()
    result[..., offset:offset + LITERALS] += read_scores(run[2], hidden).to(result.dtype)
    return result
