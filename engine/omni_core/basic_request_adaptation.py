"""Temporary next-byte adaptation from the current admitted Basic input.

The request reads actual decoder embeddings before any cue or full-window
expert mixing. A cloned small output map predicts observed adjacent bytes;
only its change from the frozen parent reaches sampling. No native weights,
saved learner, source journal, KV, or random generator is written here.
"""
from base64 import b64decode, b64encode
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json

import torch
from torch.nn import functional as F

from . import basic_shared_ttt as shared
from .basic_query_memory import _fence
from .offload import NeuralStateResourcePause
from .operation_auto_registry import PRIVATE_OPERATION
from .unlearning_fence import source_blocked


FIELD = "basicRequestAdaptation"
_WIDTH = shared.WIDTH + 1  # Bias: a useful read remains possible at an unseen byte.
_ROWS = shared.TILE + 1   # Retained read features; not a learning extent.
_BANK = 2 * shared.LITERALS * _WIDTH
_FLOATS = _BANK + _ROWS * _WIDTH
_RAM = 256 * 1024
_REQUEST = ContextVar("basic_request_adaptation", default=None)
_CAPTURE = ContextVar("basic_request_adaptation_observation", default=None)
_READ = ContextVar("basic_request_adaptation_read", default=None)


@dataclass(frozen=True)
class _Read:
    lifetime: object
    brain: object
    decoder: object
    fence: str | None
    source: tuple
    digest: str
    literal_ids: tuple
    before: torch.Tensor
    after: torch.Tensor
    features: torch.Tensor
    data: str


@dataclass
class _Lifetime:
    brain: object
    resources: ExitStack
    active: bool = True


@contextmanager
def chat_scope(brain):
    with ExitStack() as resources:
        lifetime = _Lifetime(brain, resources)
        scope = _REQUEST.set(lifetime)
        read = _READ.set(None)
        capture = _CAPTURE.set(None)
        try:
            yield
        finally:
            lifetime.active = False
            _CAPTURE.reset(capture)
            _READ.reset(read)
            _REQUEST.reset(scope)


def _eligible(brain, clean, prompt, receipt):
    return (brain.config.online_learning and type(receipt) is dict and receipt.get("committed") is True
            and receipt.get("nativeAudioInput") is None and receipt.get("inputProvenance") is None
            and type(clean) is str and bool(clean) and isinstance(prompt, torch.Tensor)
            and prompt.device.type == "cpu" and prompt.dtype == torch.long
            and prompt.ndim == 2 and prompt.shape[0] == 1)


def _source(brain, clean, prompt, receipt):
    turn, message, identity = (receipt.get(key) for key in ("turnId", "humanMessageId", "inputSha256"))
    if not all(type(value) is str and value for value in (turn, message, identity)):
        return None
    digest, count = hashlib.sha256(), 0
    for start in range(0, len(clean), 4096):
        part = clean[start:start + 4096].encode("utf-8")
        digest.update(part)
        count += len(part)
    if count < 2 or digest.hexdigest() != identity:
        return None
    tokenizer = brain.tokenizer
    end = int(prompt.shape[1]) - 1
    begin = end - count
    if (begin < 1 or int(prompt[0, begin - 1]) != tokenizer.human_id
            or int(prompt[0, end]) != tokenizer.brain_id):
        return None
    # Check the actual routed current-source bytes, not just the request's
    # declared hash or the sampled rows. Never present history to the fit.
    observed = hashlib.sha256()
    try:
        for start in range(begin, end, 4096):
            values = prompt[0, start:min(end, start + 4096)].tolist()
            observed.update(bytes(value - tokenizer.byte_offset for value in values))
    except ValueError:
        return None
    if observed.hexdigest() != identity:
        return None
    if source_blocked(brain, logical_ids=(message,), hashes=(identity,), turn_ids=(turn,)):
        return None
    ids = tuple(prompt[0, max(begin, end - _ROWS):end].tolist())
    return (turn, message, identity, _fence(brain)), ids, begin, end


def _digest(source, ids, data):
    signature = hashlib.sha256(json.dumps((source, ids), separators=(",", ":")).encode("utf-8"))
    signature.update(data.encode("ascii"))
    return signature.hexdigest()


def _frozen(request, source, ids, bank, data):
    before, after = bank[:_BANK].reshape(2, shared.LITERALS, _WIDTH).unbind()
    features = bank[_BANK:].view(_ROWS, _WIDTH)[:len(ids)]
    brain = request.brain
    return _Read(request, brain, brain.decoder, source[-1], source, _digest(source, ids, data),
                 ids, before, after, features, data)


@torch.no_grad()
def _fit(request, source, ids, begin, end, prompt, embedded):
    bank = torch.zeros(_FLOATS, dtype=torch.float32, device="cpu")
    before, after = bank[:_BANK].reshape(2, shared.LITERALS, _WIDTH).unbind()
    features = bank[_BANK:].view(_ROWS, _WIDTH)[:len(ids)]
    features[:, :-1].copy_(shared._features(embedded[0, end - len(ids):end]))
    features[:, -1] = 1
    parent = shared._READ.get()
    if parent is not None and parent[0] is request.brain:
        before[:, :-1].copy_(parent[2].weights[3])
    gradient = torch.zeros_like(before)
    tile = torch.ones((shared.TILE, _WIDTH), dtype=torch.float32, device="cpu")
    check = getattr(getattr(request.brain, "working_attention_pager", None), "check_cancelled", None)
    offset = request.brain.tokenizer.byte_offset
    for start in range(begin, end - 1, shared.TILE):
        if check is not None:
            check()
        stop = min(start + shared.TILE, end - 1)
        x = tile[:stop - start]
        x[:, :-1].copy_(shared._features(embedded[0, start:stop]))
        y = prompt[0, start + 1:stop + 1] - offset
        error = (shared.LOGIT_GAIN * F.linear(x, before)).softmax(-1)
        error[torch.arange(len(y), device="cpu"), y] -= 1
        # Fixed source order, one parent for all physical tiles, every pair
        # included. The same request has exactly one update, not one per tile.
        gradient.add_(error.T @ x)
    gradient.mul_(shared.LOGIT_GAIN / (end - begin - 1))
    after.copy_((before - 2 * gradient.clamp(-0.125, 0.125)).clamp(-4, 4))
    if not bool(torch.isfinite(bank).all()) or torch.equal(before, after):
        return None
    return _frozen(request, source, ids, bank, b64encode(bank.numpy().tobytes()).decode("ascii"))


@contextmanager
def capture_input(brain, clean, prompt, receipt):
    """Captures one successful routing forward; optional on a fresh RAM refusal."""
    request = _REQUEST.get()
    if (request is None or not request.active or request.brain is not brain or _READ.get() is not None
            or not _eligible(brain, clean, prompt, receipt)):
        yield
        return
    with ExitStack() as scratch:
        try:
            scratch.enter_context(brain.resource_policy.reserve_ram(_RAM, "Basic request-local fast-weight workspace"))
            matched = _source(brain, clean, prompt, receipt)
        except NeuralStateResourcePause:
            matched = None
        if matched is None:
            scratch.close()
            yield
            return
        source, ids, begin, end = matched
        capture = [request, brain.decoder, prompt, source, ids, begin, end, None]
        token = _CAPTURE.set(capture)
        try:
            yield
            if capture[-1] is not None and _fence(brain) == source[-1] and request is _REQUEST.get():
                request.resources.enter_context(scratch.pop_all())
                _READ.set(capture[-1])
        finally:
            _CAPTURE.reset(token)


def capture_embeddings(owner, ids, embedded):
    capture = _CAPTURE.get()
    if (capture is None or owner is not capture[1] or ids is not capture[2]
            or torch.is_grad_enabled() or embedded.device.type != "cpu"
            or embedded.ndim != 3 or embedded.shape[:2] != ids.shape):
        return
    # Basic's measured CPU full-forward trial keeps the *same* registered
    # owner and admitted input tensor. One such observation may be reused
    # only when routing returns successfully; an ordinary fallback wins.
    if capture[-1] is None or not PRIVATE_OPERATION.get():
        request, _decoder, _prompt, source, literal_ids, begin, end, _candidate = capture
        capture[-1] = _fit(request, source, literal_ids, begin, end, ids, embedded)


def read_binding(brain):
    read = _READ.get()
    return read if (read is not None and read.lifetime.active and read.brain is brain and brain.decoder is read.decoder
                    and brain.config.online_learning and _fence(brain) == read.fence) else None


@contextmanager
def private_read_scope(binding):
    token = _READ.set(binding)
    try:
        yield
    finally:
        _READ.reset(token)


def generation_binding(brain):
    read = read_binding(brain)
    return None if read is None else ("basic-request-fast-weights-v1", read.source, read.digest)


def read_logits(owner, window, logits):
    read = _READ.get()
    if (read is None or owner is not read.decoder or read_binding(read.brain) is not read
            or owner.training or torch.is_grad_enabled() or logits.device.type != "cpu" or window.device.type != "cpu"
            or window.ndim != 2 or window.shape[0] != 1 or logits.ndim != 2 or logits.shape[0] != 1):
        return logits
    offset = read.brain.tokenizer.byte_offset
    if logits.shape[-1] < offset + shared.LITERALS:
        return logits
    # Use the most recent available causal feature, including at the reply
    # role marker. Guessed bytes may condition the read but never fit it.
    x = None
    for value in reversed(window[0, -_ROWS:].tolist()):
        if value in read.literal_ids:
            x = read.features[read.literal_ids.index(value)]
            break
    if x is None:
        x = torch.zeros(_WIDTH, dtype=torch.float32, device="cpu")
        x[-1] = 1
    def scores(weight):
        return (shared.LOGIT_GAIN * F.linear(x, weight)).clamp(-shared.LOGIT_LIMIT, shared.LOGIT_LIMIT)
    delta = (scores(read.after) - scores(read.before)).clamp(-shared.LOGIT_LIMIT, shared.LOGIT_LIMIT)
    result = logits.clone()
    result[:, offset:offset + shared.LITERALS] += delta.to(result.dtype)
    return result


def checkpoint_record(brain):
    read = read_binding(brain)
    return None if read is None else {"version": 1, "sha256": read.digest, "data": read.data}


def restore(brain, record, clean, prompt, receipt):
    """Rebind a previously authenticated token continuation, without refitting."""
    if record is None:
        return
    request = _REQUEST.get()
    if (request is None or not request.active or request.brain is not brain or _READ.get() is not None
            or not _eligible(brain, clean, prompt, receipt)):
        raise ValueError("Basic request adaptation lost its admitted source")
    if (type(record) is not dict or set(record) != {"version", "sha256", "data"}
            or type(record["version"]) is not int or record["version"] != 1 or type(record["data"]) is not str
            or len(record["data"]) != 4 * ((4 * _FLOATS + 2) // 3)):
        raise ValueError("Basic request adaptation bytes differ from their exact source")
    with ExitStack() as scratch:
        scratch.enter_context(brain.resource_policy.reserve_ram(_RAM, "Basic restored request-local fast weights"))
        matched = _source(brain, clean, prompt, receipt)
        if matched is None:
            raise ValueError("Basic request adaptation lost its admitted source")
        source, ids, _begin, _end = matched
        if record["sha256"] != _digest(source, ids, record["data"]):
            raise ValueError("Basic request adaptation bytes differ from their exact source")
        raw = bytearray(b64decode(record["data"], validate=True))
        if len(raw) != _FLOATS * 4:
            raise ValueError("Basic request adaptation bytes have a different extent")
        bank = torch.frombuffer(raw, dtype=torch.float32)
        if not bool((bank.abs() <= 4).all()):
            raise ValueError("Basic request adaptation weights are out of range")
        prepared = _frozen(request, source, ids, bank, record["data"])
        request.resources.enter_context(scratch.pop_all())
        _READ.set(prepared)
