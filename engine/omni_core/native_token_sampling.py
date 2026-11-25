"""The existing native single-token sampling law, with no world callbacks.

Generator, home device and UTF-8 boundary state belong to the caller. This
helper does not accept a token, publish text, invoke an action or learn.
"""
import builtins
import gc
import sys

import torch
from torch.nn import functional as F

from . import jsonl_span_runtime as _observer
from .acceleration import acceleration_enabled
from .trusted_backend_extensions import ordinary_native_observers_qualified
from .utf8_text_boundary import Utf8TextBoundary


_WIRE_CLASS = Utf8TextBoundary
_WIRE_NAMESPACE = vars(_WIRE_CLASS)
_WIRE_DICT = _WIRE_NAMESPACE["__dict__"]
_WIRE_POLICY = _WIRE_NAMESPACE["allowed_token_ids"]
_WIRE_POLICY_CODE = _WIRE_POLICY.__code__
_WIRE_POLICY_ADDRESS = id(_WIRE_POLICY_CODE)
_WIRE_POLICY_GLOBALS = _WIRE_POLICY.__globals__
_WIRE_ACCEPT, _WIRE_COMPLETE = _WIRE_NAMESPACE["accept"], _WIRE_NAMESPACE["complete"]
_WIRE_ACCEPT_CODE, _WIRE_COMPLETE_CODE = id(_WIRE_ACCEPT.__code__), id(_WIRE_COMPLETE.fget.__code__)
_WIRE_BUILTINS = range, list
_WIRE_GC = gc.get_count, gc.get_threshold
_WIRE_STACKS = (getattr(torch._C, "_len_torch_dispatch_stack", None),
    getattr(torch._C, "_len_torch_function_stack", None))
_WIRE_TORCH = (torch.Tensor, torch.frombuffer, torch.zeros_like, torch.Tensor.__setitem__,
    torch.Tensor.__invert__, torch.Tensor.reshape, torch.Tensor.masked_fill, torch.Tensor.is_contiguous,
    torch.is_grad_enabled)
_TEXT_TRANSFER = torch.Tensor.detach, torch.Tensor.cpu, torch.Tensor.as_strided, torch.cat


def single_token_host_read(token, boundaries, generated, emission_start):
    """Reuse a required wire-validation transfer for one plain accelerator token."""
    if (not acceleration_enabled() or type(token) is not _WIRE_TORCH[0] or type(generated) is not _WIRE_TORCH[0]
            or type(boundaries) not in (tuple, list) or len(boundaries) != 1
            or type(boundary := boundaries[0]) is not _WIRE_CLASS
            or _WIRE_NAMESPACE.get("__dict__") is not _WIRE_DICT
            or _WIRE_NAMESPACE.get("accept") is not _WIRE_ACCEPT or _WIRE_NAMESPACE.get("complete") is not _WIRE_COMPLETE
            or _WIRE_CLASS.__getattribute__ is not object.__getattribute__
            or _WIRE_CLASS.__setattr__ is not object.__setattr__
            or (torch.Tensor.detach, torch.Tensor.cpu, torch.Tensor.as_strided, torch.cat) != _TEXT_TRANSFER
            or sys.getprofile is not _observer.PROFILE or sys.gettrace is not _observer.TRACE
            or _observer.profile() is not None or _observer.trace() is not None
            or getattr(sys, "monitoring", None) is not None or gc.callbacks
            or gc.get_count is not _WIRE_GC[0] or gc.get_threshold is not _WIRE_GC[1]
            or gc.get_threshold()[0] - gc.get_count()[0] < 40 or not ordinary_native_observers_qualified()
            or not _observer.matches(_WIRE_ACCEPT, _WIRE_ACCEPT_CODE)
            or not _observer.matches(_WIRE_COMPLETE.fget, _WIRE_COMPLETE_CODE)):
        return None
    state = _WIRE_DICT.__get__(boundary, _WIRE_CLASS)
    if (type(state) is not dict or set(state) != {"remaining", "minimum", "maximum", "ended"}
            or type(state["remaining"]) is not int or state["remaining"] != 0
            or type(state["ended"]) is not bool or state["ended"]
            or "remaining" in _WIRE_NAMESPACE or "ended" in _WIRE_NAMESPACE
            or type(_WIRE_NAMESPACE.get("byte_offset")) is not int or _WIRE_NAMESPACE["byte_offset"] != 3
            or type(_WIRE_NAMESPACE.get("eos_id")) is not int or _WIRE_NAMESPACE["eos_id"] != 2):
        return None
    from .exact_prefix_reuse import _modes_clear
    if (not _modes_clear() or token.device.type not in {"mps", "cuda", "xpu"}
            or token.shape != (1, 1) or token.dtype != torch.int64
            or generated.shape != (1, emission_start + 1) or generated.dtype != token.dtype
            or generated.device != token.device):
        return None
    host = token.detach().cpu()
    # Preserve the callback tensor's original physical strides, not just the
    # value. A one-element span can safely borrow either stride on this copy.
    return host.as_strided((1, 1), generated.stride()).detach()


def _wire_templates():
    templates = []
    # Same wire alphabet as the exact ByteTokenizer boundary. No model,
    # prompt data or state is retained here.
    data = bytearray(b"\1" * 261)
    data[2] = 0
    ended = bytes(data)
    data[4:131] = bytes(127)
    leads = ((0, 0), (0xC2 + 3, 0xE0 + 3), (0xE0 + 3, 0xF0 + 3), (0xF0 + 3, 0xF5 + 3))
    for start, end in leads:
        data[start:end] = bytes(end - start)
        templates.append(bytes(data))
    continuation = {}
    for minimum, maximum in ((0x80, 0xBF), (0xA0, 0xBF), (0x80, 0x9F), (0x90, 0xBF), (0x80, 0x8F)):
        data = bytearray(b"\1" * 261)
        data[minimum + 3:maximum + 4] = bytes(maximum - minimum + 1)
        continuation[minimum, maximum] = bytes(data)
    return tuple(templates), continuation, ended


_WIRE_DISALLOWED, _WIRE_CONTINUATION, _WIRE_ENDED = _wire_templates()


def _packed_cpu_wire_mask(logits, boundaries, budget):
    """TensorFold-style batched grammar masks; leave target sampling unchanged."""
    if (type(boundaries) not in (tuple, list) or not 1 <= (rows := len(boundaries)) <= 16
            or type(boundaries[0]) is not _WIRE_CLASS or type(budget) is not int
            or _WIRE_NAMESPACE.get("__dict__") is not _WIRE_DICT):
        return None
    if (type(logits) is not _WIRE_TORCH[0] or sys.getprofile is not _observer.PROFILE
            or sys.gettrace is not _observer.TRACE or _observer.profile() is not None or _observer.trace() is not None
            or getattr(sys, "monitoring", None) is not None or gc.callbacks
            or gc.get_count is not _WIRE_GC[0] or gc.get_threshold is not _WIRE_GC[1]
            or gc.get_threshold()[0] - gc.get_count()[0] < 40 or not ordinary_native_observers_qualified()
            or _WIRE_STACKS[0] is None or _WIRE_STACKS[1] is None
            or getattr(torch._C, "_len_torch_dispatch_stack", None) is not _WIRE_STACKS[0]
            or getattr(torch._C, "_len_torch_function_stack", None) is not _WIRE_STACKS[1]
            or _WIRE_STACKS[0]() or _WIRE_STACKS[1]()
            or (torch.Tensor, torch.frombuffer, torch.zeros_like, torch.Tensor.__setitem__,
                torch.Tensor.__invert__, torch.Tensor.reshape, torch.Tensor.masked_fill, torch.Tensor.is_contiguous,
                torch.is_grad_enabled) != _WIRE_TORCH
            or torch.is_grad_enabled() or logits.device.type != "cpu" or logits.dtype != torch.float32
            or logits.ndim != 2 or logits.shape != (rows, 261) or not logits.is_contiguous()
            or _WIRE_CLASS.__getattribute__ is not object.__getattribute__
            or _WIRE_NAMESPACE.get("allowed_token_ids") is not _WIRE_POLICY
            or not _observer.matches(_WIRE_POLICY, _WIRE_POLICY_ADDRESS)):
        return None
    if ("remaining" in _WIRE_NAMESPACE or "ended" in _WIRE_NAMESPACE
            or type(offset := _WIRE_NAMESPACE.get("byte_offset")) is not int or offset != 3
            or type(eos := _WIRE_NAMESPACE.get("eos_id")) is not int or eos != 2
            or _WIRE_POLICY_GLOBALS.get("range", builtins.range) is not _WIRE_BUILTINS[0]
            or _WIRE_POLICY_GLOBALS.get("list", builtins.list) is not _WIRE_BUILTINS[1]):
        return None
    try:
        data = None
        for boundary in boundaries:
            # Bypass user attribute lookups. A custom row sends the whole
            # batch through the original ordered policy calls.
            if type(boundary) is not _WIRE_CLASS:
                return None
            state = _WIRE_DICT.__get__(boundary, _WIRE_CLASS)
            if (type(state) is not dict or type(ended := state.get("ended")) is not bool
                    or type(remaining := state.get("remaining")) is not int or not 0 <= remaining <= 3
                    or "allowed_token_ids" in state or "byte_offset" in state or "eos_id" in state):
                return None
            if ended:
                template = _WIRE_ENDED
            elif remaining:
                minimum, maximum = state.get("minimum"), state.get("maximum")
                if (type(minimum) is not int or type(maximum) is not int
                        or "minimum" in _WIRE_NAMESPACE or "maximum" in _WIRE_NAMESPACE):
                    return None
                template = _WIRE_CONTINUATION.get((minimum, maximum))
                if template is None:
                    return None
            else:
                template = _WIRE_DISALLOWED[3 if budget >= 4 else 2 if budget >= 3 else int(budget >= 2)]
            if data is None:
                data = bytearray(template)
            else:
                data.extend(template)
        # No persistent row state or sharing writable masks between callers.
        return torch.frombuffer(data, dtype=torch.bool).reshape(rows, 261)
    except MemoryError:
        return None


def sampling_metrics(probabilities, selected_probability):
    """Literal scalar-read order; no combined readback or qualification."""
    likelihood = float(selected_probability.clamp_min(1e-45).log().mean().item())
    entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(dim=-1)
    return likelihood, float(entropy.mean().item())


def sample_native_token(logits, generator, *, temperature, top_k, noise, text_boundaries, remaining_tokens):
    device_type = logits.device.type
    if device_type != "cpu":
        from .ultra_device_sampling import UltraDeviceGenerator, sample_ultra_token
        if type(generator) is UltraDeviceGenerator:
            return sample_ultra_token(logits, generator, temperature=temperature, top_k=top_k,
                noise=noise, text_boundaries=text_boundaries, remaining_tokens=remaining_tokens)
    if noise > 0:
        jitter = torch.randn(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
        logits = logits + float(noise) * jitter
    logits = logits / max(float(temperature), 1e-4)
    if text_boundaries is not None:
        disallowed = (_packed_cpu_wire_mask(logits, text_boundaries, remaining_tokens)
            if device_type == "cpu" and acceleration_enabled() else None)
        if disallowed is None:
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for row, boundary in enumerate(text_boundaries):
                mask[row, boundary.allowed_token_ids(remaining_tokens)] = True
            logits = logits.masked_fill(~mask, -float("inf"))
        else:
            logits = logits.masked_fill(disallowed, -float("inf"))
    if top_k > 0 and top_k < logits.shape[-1]:
        values, indices = torch.topk(logits, top_k, dim=-1)
        probabilities = F.softmax(values.float(), dim=-1)
        sample = torch.multinomial(probabilities, 1, generator=generator)
        token = indices.gather(-1, sample)
        selected_probability = probabilities.gather(-1, sample)
    else:
        probabilities = F.softmax(logits.float(), dim=-1)
        token = torch.multinomial(probabilities, 1, generator=generator)
        selected_probability = probabilities.gather(-1, token)
    log_probability, entropy = sampling_metrics(probabilities, selected_probability)
    return token, log_probability, entropy
