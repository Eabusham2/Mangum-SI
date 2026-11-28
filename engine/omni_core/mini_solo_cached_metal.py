"""Exact optional device tiles for the first ordinary format-8 cache prefill."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256

import torch

from .mini_connected_cpu_acceleration import _Projection, _projection
from .mini_connected_metal_acceleration import _DeviceProjection, _optional


_CACHED_FORWARD = ContextVar("omni_mini_solo_first_cached_forward", default=None)
_CACHED_APPEND = ContextVar("omni_mini_solo_first_cached_append", default=None)
_MAX_CACHED_PROMPT = 128
_LAST_CUDA_APPEND_STEP = 3


@contextmanager
def solo_cached_forward(callback, *, append=None):
    token = _CACHED_FORWARD.set(callback)
    append_token = _CACHED_APPEND.set(append)
    try:
        yield
    finally:
        _CACHED_APPEND.reset(append_token)
        _CACHED_FORWARD.reset(token)


@contextmanager
def private_cached_prefix():
    from .exact_prefix_reuse import _REQUEST

    token = _REQUEST.set(None)
    try:
        yield
    finally:
        _REQUEST.reset(token)


class _PrefillTiles:
    def __init__(self, window, cancelled, unrepresentable):
        self.window, self.cancelled, self.unrepresentable = window, cancelled, unrepresentable

    def project(self, source, activity):
        entered = False

        def project(arena):
            nonlocal entered
            entered = True
            return arena.project(source, activity)

        try:
            result = self.window(((source.layout, activity.shape[0]),), project, self.cancelled)
        except (RuntimeError, ValueError, TypeError, OSError, OverflowError) as error:
            if entered or not _optional(error):
                raise  # Actual asynchronous work/retirement is never guessed away.
            result = None
        if result is None:
            if entered:
                raise RuntimeError("Mini cached device tile entered without a completed result")
            raise self.unrepresentable("Mini cached device window was not admitted")
        return result


class _PrefillProjection(_DeviceProjection):
    # These are separate bounded windows, not 512 tiles in a single arena.
    max_tiles = 32

    @property
    def unrepresentable(self):
        return self.arena.unrepresentable

    def project(self, layer, source, rows):
        if self.device_calls >= self.max_tiles:
            return _Projection.project(self, layer, source, rows)
        return super().project(layer, source, rows)


class _AppendProjection(_PrefillProjection):
    minimum_rows = maximum_rows = 1

    def project(self, layer, source, rows):
        # A stock invalidation may rebuild instead of appending. Never
        # redirect a rebuilt tile if it already retired the old K/V owners.
        if any(view._closed or view._close_pending or getattr(view, "_tail_retirement_pending", False)
               for pair in self.cache.attention for view in (pair.key, pair.value)):
            self.device_refused = True
        count = self.device_calls
        key = id(layer), len(rows)
        if self.recipe is not None and key in self.device_keys:
            pager = self.cache.attention[0].key.pager
            with pager._state_lock:
                if (count >= len(self.recipe) or self.recipe[count] != key or pager._closing or pager._closed
                        or pager._allocated_spill_bytes or pager._owned_spill_leases or pager._device_resident_bytes
                        or pager._migration_pins or pager._fixed_read_pins or pager._fixed_write_pins):
                    self.device_refused = True
        value = super().project(layer, source, rows)
        if self.device_calls != count:
            self.trace.append(key)
        return value


def cached_device_forward(source, kernel, cpu_keys, window, body, cancelled, *, projection, device_keys=None,
                          append_cache=None, append_recipe=None):
    # The stock pager may poll its actual live controls between operators.
    # Hold device buffers only in each sealed projection, not around the
    # prefill body, returned cache, or sampler.
    mode_type = _AppendProjection if append_cache is not None else _PrefillProjection
    mode = mode_type(source, kernel, cpu_keys, _PrefillTiles(window, cancelled, projection.unrepresentable),
        device_keys=device_keys)
    if append_cache is not None:
        mode.cache, mode.recipe, mode.trace = append_cache, append_recipe, []
    with _projection(mode):
        result = body()
    observed = (mode.exact and not mode.refused and not mode.device_refused,
        frozenset(mode.device_seen), mode.device_calls)
    return result, (*observed, tuple(mode.trace)) if append_cache is not None else observed


def _cache_parts(decoder, cache, maximum):
    from .model import _AttentionInferenceCache, _DecoderInferenceCache, _WorkspaceInferenceChunk

    if (type(cache) is not _DecoderInferenceCache or type(cache.length) is not int or not 1 <= cache.length <= maximum
            or len(cache.workspace) > cache.length or len(cache.attention) != len(decoder.blocks)
            or any(type(item) is not _WorkspaceInferenceChunk for item in cache.workspace)
            or any(type(item) is not _AttentionInferenceCache for item in cache.attention)):
        raise ValueError("Mini device comparison needs the stock invocation cache")
    return (tuple((item.queries, item.mass, item.weighted_values) for item in cache.workspace),
            tuple((item.key, item.value) for item in cache.attention))


def _resident_append_class(pager, workspace, attention):
    """Normalize the unchanged CPU cache work, never a measured speed claim."""
    if (pager._allocated_spill_bytes or pager._owned_spill_leases or pager._device_resident_bytes
            or pager._retained_context_pools or not attention):
        return None
    workspace_shape, sequence_shape, headroom = [], [], 0
    for chunk in workspace:
        for view in chunk:
            pages = tuple(pager._pages[identifier] for identifier in view.pages)
            if any(page.path is not None or page.capacity is not None for page in pages):
                return None
            workspace_shape.append((view.shape, view.dtype, tuple((page.shape, page.size) for page in pages)))
            headroom += sum(page.size for page in pages)  # One additional full workspace image covers replacement.
    for group in attention:
        for view in group:
            limit = view._page_tokens
            if (type(limit) is not int or limit < 1 or view._has_split_layout or view._fixed_writer
                    or getattr(view, "_split_readers", 0) or getattr(view, "_unretired_staged", None)
                    or len(view.pages) != len(view.ends)):
                return None
            shape = view.shape
            row_shape = (*shape[:view.axis], *shape[view.axis + 1:])
            previous, row_bytes = 0, None
            for index, (identifier, end) in enumerate(zip(view.pages, view.ends, strict=True)):
                page = pager._pages[identifier]
                rows = end - previous
                if (not 1 <= rows <= limit or index + 1 < len(view.pages) and rows != limit
                        or page.shape != (rows, *row_shape) or page.dtype != view.dtype
                        or page.path is not None or page.capacity is not None or page.size % rows
                        or row_bytes is not None and row_bytes != page.size // rows):
                    return None
                previous, row_bytes = end, page.size // rows
            if previous != view.length or not row_bytes:
                return None
            # Match stock allocation branches, including the separate hot
            # shape/threshold. The read-only CPU prefix may grow by full
            # pages; the next mutable page's capacity/placement does not.
            hot = view.axis == 2 and view.dtype == torch.float32 and row_shape in ((1, 4, 64), (1, 8, 64))
            phase = "new" if rows == limit else "hot" if hot and 16 <= rows < 256 else "coalesce"
            sequence_shape.append((view.axis, row_shape, view.dtype, limit, row_bytes, phase,
                view._fixed_tail, view._retained_context))
            headroom += limit * row_bytes  # Upper envelope for one owned K/V tail replacement.
    if pager.resident_budget_bytes - pager._resident_bytes < headroom:
        return None
    # Pin the metadata work as well: a new page-count class cannot inherit
    # the checked walk/timing of this representative resident class.
    return len(pager._pages), tuple(workspace_shape), tuple(sequence_shape), headroom


def require_append_cache(decoder, cache, *, measure_demand=False, normalize=False):
    """Only the exclusive resident CPU page set; report its data-free demand."""
    from .working_attention_paging import PagedTensorSequence, SavedActivityTensor, _ActivityPage

    workspace, attention = _cache_parts(decoder, cache, decoder.config.max_seq_len - 1)
    pager = decoder._working_pager()
    with pager._state_lock:
        if (pager._closing or pager._closed or pager._migration_pins or pager._fixed_read_pins or pager._fixed_write_pins
                or pager._cold_unreturned_pages or not 1 <= len(pager._pages) <= 4096):
            raise ValueError("Mini append cannot use a competing or unsettled cache pager")
        seen = set()
        demand = sha256() if measure_demand else None
        for groups, expected in ((workspace, SavedActivityTensor), (attention, PagedTensorSequence)):
            if demand is not None:
                demand.update(repr((expected.__name__, len(groups))).encode("ascii"))
            for group in groups:
                for view in group:
                    if (type(view) is not expected or view.pager is not pager or view._closed or not view.pages
                            or getattr(view, "_close_pending", False) or getattr(view, "_tail_retirement_pending", False)
                            or expected is PagedTensorSequence and view.length != cache.length):
                        raise ValueError("Mini append found a foreign or incomplete retained cache")
                    if demand is not None:
                        demand.update(repr((tuple(view.shape), str(view.dtype), getattr(view, "axis", None), len(view.pages))).encode("ascii"))
                    for identifier in view.pages:
                        page = pager._pages.get(identifier)
                        if (identifier in seen or type(page) is not _ActivityPage or page.references != 1
                                or page.retiring or page.retire_unreturned or page.unlink_confirmed
                                or type(page.tensor) is not torch.Tensor or page.tensor.device.type != "cpu"):
                            raise ValueError("Mini append needs exclusively owned resident CPU pages")
                        seen.add(identifier)
                        # No identities or learned/activation bytes survive
                        # in this independently measured work-shape receipt.
                        if demand is not None:
                            demand.update(repr((page.shape, str(page.dtype), page.size, page.capacity, page.retained_context)).encode("ascii"))
        if seen != set(pager._pages):
            raise ValueError("Mini append cannot borrow an unrelated working page")
        exact = demand.digest() if demand is not None else None
        return (exact, _resident_append_class(pager, workspace, attention)) if normalize else exact


def same_cache_append(previous, current):
    return (type(current) is type(previous) and current.length == previous.length + 1
        and current.signature == previous.signature and current.workspace is previous.workspace
        and current.attention is previous.attention)


def private_prefill_receipt(decoder, result, *, borrowed=None):
    """Read the bounded CPU logits and actual cache pages during the cold parity arms."""
    from .cached_activity_snapshot import retire_activity_siblings
    from .working_attention_paging import PagedTensorSequence, SavedActivityTensor

    logits, cache = result
    pager = decoder._working_pager()
    try:
        maximum = _MAX_CACHED_PROMPT + (_LAST_CUDA_APPEND_STEP if borrowed is not None else 0)
        workspace, attention = _cache_parts(decoder, cache, maximum)
        values = (logits, cache.hidden_sum, cache.memory_hidden, cache.neural_state,
                  *(value for group in (*workspace, *attention) for value in group))
        pages = sum(len(value.pages) for value in values if type(value) in (PagedTensorSequence, SavedActivityTensor))
        if pages > 4096 or len(values) > 4096:
            raise ValueError("Mini device comparison cache proof exceeds its exact metadata bound")

        def bits(value):
            if value is None:
                return None
            if type(value) is torch.Tensor and value.device.type == "cpu" and value.is_contiguous():
                flat = value.detach().reshape(-1)
                if flat.numel() and flat.stride(0) != 1:
                    raise ValueError("Mini cache proof cannot borrow a strided CPU byte view")
                return (tuple(value.shape), str(value.dtype), sha256(memoryview(flat.view(torch.uint8).numpy())).digest())
            if (type(value) not in (PagedTensorSequence, SavedActivityTensor) or value.pager is not pager or value._closed):
                raise ValueError("Mini cache proof found foreign activity")
            geometry = (value.axis, tuple(value.ends)) if type(value) is PagedTensorSequence else ()
            return (type(value), tuple(value.shape), str(value.dtype), geometry,
                    tuple(page[1:] for page in pager.content_signatures(tuple(value.pages))))

        with pager.resource_policy.reserve_ram(32768 + 768 * (pages + len(values)),
                "Mini private cached device exact page proof", _optional_coalesced=True):
            return (cache.length, tuple(bits(value) for value in values[:4]),
                    tuple(tuple(map(bits, group)) for group in workspace),
                    tuple(tuple(map(bits, group)) for group in attention))
    except BaseException as error:
        if borrowed is None:
            # Only a new prefill cache is unowned if the observer fails. A
            # borrowed append remains in the generator's original holder.
            retire_activity_siblings((cache,), operation_error=error)
        raise
