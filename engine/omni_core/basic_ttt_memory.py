"""Basic-only recurrent parametric memory; independent of its packed weights.

The linear map and nonlinear MLP predict observed bytes from causal prefix
features. A chunk starts from the previous weights, not a fresh adapter. Only
the existing observed chat/learning transactions publish the new state.
"""
from base64 import b64decode, b64encode
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
import math

import torch
from torch.nn import functional as F

from . import basic_weight_protection as ewc


FIELD = "basic_ttt_memory"
OWNER = "_basic_ttt_memory"
WIDTH, INNER, ALPHABET, HISTORY, CHUNK = 32, 24, 256, 32, 64
SHAPES = ((ALPHABET, WIDTH), (INNER, WIDTH), (ALPHABET, INNER))
SCRATCH = 1024 * 1024 + ewc.working_ram(SHAPES)
READ_RAM = 384 * 1024
MLP_PERIOD = 4
_CHAT = ContextVar("basic_ttt_chat", default=None)
_TEACH = ContextVar("basic_ttt_teaching", default=None)


@dataclass(frozen=True)
class Memory:
    linear: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    momentum: tuple
    writes: int = 0
    surprise: float = math.log(ALPHABET)
    protection: ewc.Protection | None = None

    @property
    def weights(self):
        return self.linear, self.down, self.up

    @classmethod
    def empty(cls):
        weights = tuple(torch.zeros(shape, dtype=torch.float32) for shape in SHAPES)
        weights[1].copy_(torch.eye(INNER, WIDTH) * 0.5)
        return cls(*weights, tuple(torch.zeros_like(weight) for weight in weights))


def _features(prefix):
    # Recent byte order plus a quieter wider-context signal. Reserve the
    # first coordinate as a bias; stable features need no model RNG.
    prefix = prefix[-HISTORY:]
    result = [1.0] + [0.0] * (WIDTH - 1)
    key = 2166136261
    for index, value in enumerate(reversed(prefix)):
        key = ((key ^ value) * 16777619) & 0xffffffff
        if index in (0, 1, 2, 3, 7, 15, 31):
            result[1 + key % (WIDTH - 1)] += (1 if key & 0x80000000 else -1) / math.sqrt(index + 1)
        result[1 + (value * 131) % (WIDTH - 1)] += 0.0625
    return result


def _predictions(weights, x):
    linear, down, up = weights
    return F.linear(x, linear), F.linear(F.gelu(F.linear(x, down)), up)


def _score_errors(scores, targets, scale):
    error = scores.detach().softmax(dim=-1)
    error[torch.arange(len(targets)), targets] -= 1
    return error * scale


def read(memory, prefix):
    return sum(_predictions(memory.weights, torch.tensor(_features(prefix), dtype=torch.float32))) * 0.5


def _examples(span, prefix):
    context = prefix[-HISTORY:] + span
    start = min(len(prefix), HISTORY)
    rows = [_features(context[max(0, at - HISTORY):at]) for at in range(start, len(context))]
    return torch.tensor(rows, dtype=torch.float32), torch.tensor(list(span), dtype=torch.long)


def _update(memory, examples):
    x, y = examples
    # No graph reaches the packed brain. Only these independent fast
    # learners receive a next-token gradient from already observed bytes.
    with torch.inference_mode(False), torch.enable_grad():
        x, y = x.clone(), y.clone()
        deep_write = memory.writes % MLP_PERIOD == 0
        count = 3 if deep_write else 1
        params = tuple(weight.detach().clone().requires_grad_() for weight in memory.weights[:count])
        if deep_write:
            linear, mlp = _predictions(params, x)
            loss = 0.5 * (F.cross_entropy(linear, y) + F.cross_entropy(mlp, y))
        else:
            linear = F.linear(x, params[0])
            loss = F.cross_entropy(linear, y)
        error = float(loss.detach())
        if not math.isfinite(error):
            return memory
        gradients = torch.autograd.grad(loss, params)
        surprise = error / max(0.5, memory.surprise)
        rate = 0.30 * min(2.0, max(0.25, surprise))
        decay = 0.0002 * min(2.0, surprise)
        velocities = tuple(0.65 * past - rate * grad.clamp(-0.5, 0.5)
                           for past, grad in zip(memory.momentum, gradients)) + memory.momentum[count:]
        updated = tuple(ewc.protect(weight.detach() * (1 - decay) + velocity,
                            memory.protection, index).clamp(-4, 4)
                        for index, (weight, velocity) in enumerate(zip(params, velocities))) + memory.weights[count:]
        with torch.no_grad():
            if deep_write:
                hidden = F.linear(x, params[1])
                inner = F.gelu(hidden)
                derivative = 0.5 * (1 + torch.erf(hidden / math.sqrt(2))) + (
                    hidden * torch.exp(-0.5 * hidden.square()) / math.sqrt(2 * math.pi))
                output = _score_errors(mlp, y, 0.5)
                diagonal = (ewc.outer_diagonal(_score_errors(linear, y, 0.5), x),
                            ewc.outer_diagonal((output @ params[2]) * derivative, x),
                            ewc.outer_diagonal(output, inner))
            else:
                diagonal = (ewc.outer_diagonal(_score_errors(linear, y, 1.0), x),)
            next_protection = ewc.consolidate(memory.protection, updated, diagonal)
    if next_protection is None:
        return memory
    return Memory(*updated, velocities, memory.writes + 1, 0.95 * memory.surprise + 0.05 * error, next_protection)


def observe(memory, source, *, guided=False, preceding=b""):
    """Chronological observed updates, or a bounded, model-scored Learn pass."""
    for start in range(0, len(source), CHUNK * 4 if guided else CHUNK):
        end = min(len(source), start + (CHUNK * 4 if guided else CHUNK))
        if guided:
            # Let the current memory rank passes by prediction error and
            # diversity. The native Learn pipeline still learns every span.
            ranked = []
            for offset in range(start, end, CHUNK):
                span = source[offset:min(end, offset + CHUNK)]
                prefix = (preceding + source[max(0, offset - HISTORY):offset])[-HISTORY:]
                examples = _examples(span, prefix)
                with torch.no_grad():
                    x, y = examples
                    error = F.cross_entropy(sum(_predictions(memory.weights, x)) * 0.5, y).item()
                ranked.append((error * math.sqrt(len(set(span)) / len(span)), offset, examples))
            memory = _update(memory, max(ranked, key=lambda row: (row[0], -row[1]))[2])
        else:
            prefix = (preceding + source[max(0, start - HISTORY):start])[-HISTORY:]
            memory = _update(memory, _examples(source[start:end], prefix))
    return memory


def encode_state(memory, fence):
    values = [b64encode(value.detach().contiguous().numpy().tobytes()).decode("ascii")
              for value in (*memory.weights, *memory.momentum)]
    record = {"version": 1, "fence": fence, "writes": memory.writes,
              "surprise": memory.surprise, "values": values}
    if memory.protection is not None:
        record[ewc.FIELD] = ewc.encode(memory.protection)
    return record


def decode_state(record, fence, *, include_protection=True):
    if (type(record) is not dict or record.get("version") != 1 or "fence" not in record or record["fence"] != fence
            or type(record.get("writes")) is not int or not 0 < record["writes"] < (1 << 53)
            or type(record.get("surprise")) not in (int, float) or not 0 < record["surprise"] <= 32
            or type(record.get("values")) is not list or len(record["values"]) != 6):
        return None
    tensors = []
    for value, shape in zip(record["values"], SHAPES * 2):
        size = math.prod(shape) * 4
        if type(value) is not str or len(value) != ((size + 2) // 3) * 4:
            return None
        try:
            raw = bytearray(b64decode(value, validate=True))
        except ValueError:
            return None
        if len(raw) != size:
            return None
        tensor = torch.frombuffer(raw, dtype=torch.float32).reshape(shape)
        if not bool((tensor.abs() <= 4).all()):
            return None
        tensors.append(tensor)
    prior = None
    if include_protection and ewc.FIELD in record:
        prior = ewc.decode(record[ewc.FIELD], SHAPES, limit=4)
        if prior is None:
            return None
    return Memory(*tensors[:3], tuple(tensors[3:]), record["writes"], float(record["surprise"]), prior)


def _fence(brain):
    from .basic_query_memory import _fence as source_fence_identity
    return source_fence_identity(brain)


def metadata(brain):
    record = getattr(brain, OWNER, None)
    return {FIELD: record} if record is not None and record["fence"] == _fence(brain) else {}


def restore(brain, record):
    fence = _fence(brain)
    with ewc.reserve_restore(brain, record, fence, SHAPES):
        if decode_state(record, fence) is not None and _fence(brain) == fence:
            setattr(brain, OWNER, record)


@contextmanager
def chat_scope(brain):
    record = getattr(brain, OWNER, None)
    reservation = (brain.resource_policy.reserve_ram(READ_RAM, "Basic fast-weight read workspace")
                   if record is not None or brain.config.online_learning else nullcontext())
    with reservation:
        work = [brain, record, decode_state(record, _fence(brain), include_protection=False)]
        token = _CHAT.set(work)
        try:
            yield
        finally:
            _CHAT.reset(token)


@contextmanager
def teaching_scope(brain):
    from .basic_learning import basic_domain_for_brain
    token = _TEACH.set(brain if basic_domain_for_brain(brain) is not None else None)
    try:
        yield
    finally:
        _TEACH.reset(token)


def remember(brain, text, *, guided=False):
    run = _CHAT.get()
    if guided:
        if _TEACH.get() is not brain:
            return
    elif run is None or run[0] is not brain or not brain.config.online_learning:
        return
    if not text:
        return
    fence = _fence(brain)
    with brain.resource_policy.reserve_ram(SCRATCH, "Basic fast-weight memory update"):
        state = decode_state(getattr(brain, OWNER, None), fence) or Memory.empty()
        # Bound the working copy even for very large admitted records.
        preceding = b""
        for start in range(0, len(text), CHUNK * 8):
            source = text[start:start + CHUNK * 8].encode("utf-8")
            state = observe(state, source, guided=guided, preceding=preceding)
            preceding = (preceding + source)[-HISTORY:]
        if state.writes:
            record = encode_state(state, fence)
            if _fence(brain) == fence:
                setattr(brain, OWNER, record)
                if run is not None and run[0] is brain:
                    run[1:] = [record, replace(state, protection=None)]


def read_logits(owner, window, logits):
    run = _CHAT.get()
    if run is None or run[0].decoder is not owner or logits.device.type != "cpu":
        return logits
    brain = run[0]
    record = getattr(brain, OWNER, None)
    fence = _fence(brain)
    if record is None or record["fence"] != fence:
        return logits
    cached_record, state = run[1:]
    if record is not cached_record:
        # An atomic host publication can rebind an equivalent saved record.
        from .operation_auto_registry import PRIVATE_OPERATION

        if PRIVATE_OPERATION.get():
            # Best Work borrows the foreground binding. A private request
            # must not publish a refreshed cache into that owner's scope.
            with brain.resource_policy.reserve_ram(READ_RAM, "Basic private fast-weight read workspace"):
                return _apply_read_logits(brain, window, logits, decode_state(record, fence, include_protection=False))
        state = decode_state(record, fence, include_protection=False)
        run[1:] = [record, state]
    return _apply_read_logits(brain, window, logits, state)


def _apply_read_logits(brain, window, logits, state):
    if state is None:
        return logits
    offset = brain.tokenizer.byte_offset
    if logits.shape[-1] < offset + ALPHABET:
        return logits
    prefix_rows = window[:, -HISTORY:].tolist()
    result = logits.clone()
    for index, row in enumerate(prefix_rows):
        prefix = bytes(int(token) - offset for token in row if offset <= token < offset + ALPHABET)
        result[index, offset:offset + ALPHABET] += (0.15 * read(state, prefix)).clamp(-0.75, 0.75).to(logits.dtype)
    return result
