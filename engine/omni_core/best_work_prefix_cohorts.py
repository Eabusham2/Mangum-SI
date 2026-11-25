"""Read-only duplicate-prefix census for one actual ready Best Work wave.

The partition is scheduling data, not a prefix source, cache read permit,
trial invocation, or replacement for the live feature bank's source proof.
Its index groups never change request order or share a response or sampler.
"""
from __future__ import annotations

from .generation_forward import NativeForwardRequest
from .generation_invocation import GenerationInvocation


_RAW_CHECK_BYTES = 256 * 1024
_MIN_PREFIX_TOKENS = 32  # Same eligibility floor as the existing CPU bank.
_EMPTY = object()


def _coordinate_match(value):
    return (type(value) is tuple and len(value) == 3 and type(value[0]) is int
            and type(value[1]) is int and value[0] == value[1] == 0 and value[2] is None)


def _check_stop(stopped):
    if stopped(): raise InterruptedError("Best Work prefix census stopped")


def _ready(request, decoder):
    if type(request) is not NativeForwardRequest: return False
    fields = vars(request)
    frame = fields.get("invocation")
    return (fields.get("decoder") is decoder and type(frame) is GenerationInvocation
            and all(fields.get(name) is False for name in ("running", "done", "closed", "taken"))
            and all(fields.get(name, _EMPTY) is None for name in ("result", "error"))
            and not any(fields.get(name) is not None for name in ("_pure_delta_preparation",
                "_native_pure_delta_consumer", "_native_staged_readout_capture")))


def _binding(tensor, *, window=False):
    import torch
    from .standard_regional_tensor_read import _binding as native_binding
    if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu"
            or tensor.layout != torch.strided or not tensor.is_contiguous()
            or tensor.is_conj() or tensor.is_neg() or tensor.is_inference() or tensor.requires_grad
            or tensor.numel() == 0):
        return None
    if window:
        if (tensor.dtype != torch.long or tensor.ndim != 2 or tensor.shape[0] < 1
                or tensor.shape[1] < _MIN_PREFIX_TOKENS): return None
    elif (tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or tensor.ndim not in (1, 2)):
        return None
    # A strided one-element view can report contiguous but disallow a
    # copy-free reinterpretation; never materialize it for the optional census.
    if tensor.stride(-1) != 1: return None
    return native_binding(tensor)


def _prefix(request, decoder, runtime):
    from .standard_regional_generation import ACTIVITY_FIELD, StandardGenerationActivity
    from .standard_regional_history import StandardRegionalHistory, StandardRegionalSource
    fields = vars(request)
    if (fields.get("use_cache") is not True or fields.get("cache", _EMPTY) is not None
            or fields.get("_layer_loop", _EMPTY) is not None or not _coordinate_match(fields.get("prefix_coordinates"))):
        return None
    signature = fields.get("signature")
    if (type(signature) is not tuple or len(signature) != 3 or type(signature[0]) is not str
            or signature[0] != "standard-regional-generation-v1"):
        return None
    window, cue = fields.get("window"), fields.get("cue", _EMPTY)
    window_binding = _binding(window, window=True)
    cue_binding = None if cue is None else _binding(cue)
    if window_binding is None or cue is not None and cue_binding is None: return None
    if request.invocation.owners.get(id(decoder)) is not decoder: return None
    activity = request.invocation.state_for(decoder).get(ACTIVITY_FIELD)
    if (type(activity) is not StandardGenerationActivity or activity.root() is not decoder
            or activity.runtime is not runtime or activity.closed or activity.cycle != 0 or activity.pending is not None):
        return None
    history, source = activity.history, activity.source
    if (type(history) is not StandardRegionalHistory or history.runtime is not runtime
            or history._closed or history._phase is not None or history._root is not None
            or history._retired or history._retired_work or type(history.best_pick) is not bool):
        return None
    if (type(source) is not StandardRegionalSource or source._closed or source.runtime is not runtime
            or source.window is not window or source.cue is not cue or source.window_start != 0
            or source.exact_count != 0 or source.exact_binding is not None or source.internal_cycle != 0
            or source.generated_length != window.shape[1] or type(source.records) is not tuple
            or len(source.records) != window.shape[1]):
        return None
    # Source rows and versions are already held by their actual typed
    # owner; don't copy its history, borrow a result, or execute a forward.
    layout = window_binding[3:8], None if cue_binding is None else cue_binding[3:8], history.best_pick
    source_declaration = (source.keys, source.records, source.cue_sha, source.window_sha)
    if source._seal != (id(window), source.generated_length, 0, 0, 0, None, *source_declaration):
        return None
    guard = (id(request.invocation), id(activity), id(history), id(source), id(source._seal), id(signature),
        window_binding, cue_binding, layout)
    return layout, guard, signature, window, cue, source_declaration


def _equal_bytes(left, right, stopped):
    if left is right: return True
    if left is None or right is None: return False
    import torch
    # No numerical equality (NaN payloads and signed zero are significant).
    # Flatten/reinterpret are views of validated contiguous storage, not
    # dense materializations. Bound the duration of every Stop poll.
    a = left.detach().reshape(-1).view(torch.uint8)
    b = right.detach().reshape(-1).view(torch.uint8)
    if a.numel() != b.numel(): return False
    for start in range(0, a.numel(), _RAW_CHECK_BYTES):
        _check_stop(stopped)
        if not torch.equal(a[start:start + _RAW_CHECK_BYTES], b[start:start + _RAW_CHECK_BYTES]): return False
    return True


def _digest(value, hash_tensor):
    digest = hash_tensor(value)
    if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Best Work prefix census needs its full tensor digest")
    return digest


def ordered_fresh_standard_prefix_cohorts(requests, decoder, *, stopped, hash_tensor=None):
    """Return frozen, first-leader-ordered groups of original indexes or None.

    Noneligible but ready members stay singleton. Reuse the original source's
    sealed digests as lookup indexes, as in TensorFold's prefix cache. Neither
    these indexes nor an explicit diagnostic hasher replace raw-byte equality.
    """
    from .exact_prefix_reuse import _modes_clear
    from .model import OmniDecoder
    from .standard_regional import standard_regional_for
    if (type(requests) is not tuple or len(requests) < 2 or type(decoder) is not OmniDecoder
            or decoder.training is not False or not _modes_clear()): return None
    if (not all(_ready(request, decoder) for request in requests)
            or len({id(request) for request in requests}) != len(requests)
            or len({id(request.invocation) for request in requests}) != len(requests)):
        return None
    runtime = standard_regional_for(decoder)
    if (runtime is None or runtime._closed or runtime.working_pager is None
            or runtime.working_pager is not decoder._working_pager()): return None
    _check_stop(stopped)
    prepared = tuple(_prefix(request, decoder, runtime) for request in requests)
    layouts = {}
    for row in prepared:
        if row is not None: layouts[row[0]] = layouts.get(row[0], 0) + 1
    if not any(count >= 2 for count in layouts.values()): return None

    groups, leaders = [], {}
    for index, row in enumerate(prepared):
        _check_stop(stopped)
        if row is None or layouts[row[0]] < 2:
            groups.append([index]); continue
        layout, _guard, signature, window, cue, source = row
        if hash_tensor is None:
            # The source already hashed these tensors under its read fence
            # at admission. A stale digest can only nominate a candidate;
            # the original live bytes and custody still have to match below.
            cue_sha, window_sha = source[2:]
            if type(window_sha) is not str or type(cue_sha) is not str:
                return None
            key = layout, window_sha, cue_sha
        else:
            key = layout, _digest(window, hash_tensor), None if cue is None else _digest(cue, hash_tensor)
        _check_stop(stopped)
        if not _modes_clear(): return None
        peers = leaders.setdefault(key, [])
        for owner, group in peers:
            _layout, _origin, owner_signature, original_window, original_cue, owner_source = prepared[owner]
            if (owner_signature == signature and owner_source == source
                    and _equal_bytes(original_window, window, stopped)
                    and _equal_bytes(original_cue, cue, stopped)):
                group.append(index)
                break
        else:
            group = [index]; groups.append(group); peers.append((index, group))
    _check_stop(stopped)
    if not _modes_clear() or not any(len(group) > 1 for group in groups): return None
    if (standard_regional_for(decoder) is not runtime or runtime._closed
            or runtime.working_pager is not decoder._working_pager()): return None
    for request, old in zip(requests, prepared):
        if not _ready(request, decoder): return None
        new = _prefix(request, decoder, runtime)
        if (old is None) != (new is None) or old is not None and old[1] != new[1]: return None
    _check_stop(stopped)
    # Return only indexes, preserving each original first occurrence.
    return tuple(tuple(group) for group in groups)
