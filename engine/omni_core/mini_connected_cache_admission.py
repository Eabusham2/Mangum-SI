"""One private CPU copy admission for a flat connected Mini frontier."""
from __future__ import annotations

import torch

from .cached_activity_snapshot import CacheFork
from .connected_regions import _ConnectedInferenceCache
from .model import _AttentionInferenceCache, _WorkspaceInferenceChunk
from .working_attention_paging import PagedTensorSequence, SavedActivityTensor, WorkingAttentionPager


# This is an optional short-frontier optimization, not a new cache capacity.
_MAX_COORDINATES = 8192
_CHANGED = "connected lookahead cache changed during private copy"


def _part(value, page_kind):
    if value is None:
        return 0, None
    if type(value) is torch.Tensor:
        if (value.device.type != "cpu" or value.layout != torch.strided or value.is_quantized
                or value.is_inference() or value.is_conj() or value.is_neg()):
            raise ValueError("connected lookahead needs exact strided CPU cache statistics")
        storage = value.untyped_storage()
        return value.numel() * value.element_size(), (
            id(value), storage._cdata, storage.nbytes(), value._version, value.dtype,
            tuple(value.shape), value.stride(), value.storage_offset(),
        )
    if type(value) is not page_kind:
        raise ValueError("connected lookahead cache has an unknown activity owner")
    pager = value.pager
    if type(pager) is not WorkingAttentionPager or pager.compute_device.type != "cpu":
        raise ValueError("connected lookahead needs its original CPU activity pager")
    with pager._state_lock:
        if (pager._closed or pager._closing or value._closed or type(value.pages) is not list
                or len(value.pages) > _MAX_COORDINATES):
            raise ValueError("connected lookahead activity is not available to share")
        if page_kind is PagedTensorSequence:
            if (value._close_pending or value._fixed_writer or getattr(value, "_tail_retirement_pending", False)
                    or getattr(value, "_unretired_staged", None) or type(value.ends) is not list
                    or len(value.ends) != len(value.pages)):
                raise ValueError("connected lookahead requires a settled KV cursor")
            layout = value.shape, value.axis, tuple(value.ends), value._page_tokens, value._has_split_layout
        else:
            if value.device.type != "cpu":
                raise ValueError("connected lookahead needs CPU workspace activity")
            layout = value.shape, id(value._restore_image)
        for identifier in value.pages:
            page = pager._pages.get(identifier)
            if (page is None or page.retiring or page.retire_unreturned or page.references < 1
                    or page.tensor is not None and page.tensor.device.type != "cpu"):
                raise ValueError("connected lookahead lost a retained CPU activity page")
        return 0, (id(value), id(pager), value.dtype, layout, tuple(value.pages))


def _census(cache):
    if type(cache) is not _ConnectedInferenceCache or type(cache.length) is not int or cache.length < 1:
        raise ValueError("connected lookahead requires an initialized native cache")
    columns = cache.workspace, cache.attention, cache.temporal, cache.hidden_sum, cache.nested
    if (any(type(column) is not list or len(column) != len(cache.workspace) for column in columns)
            or not 0 < len(cache.workspace) <= _MAX_COORDINATES // len(columns)
            or any(child is not None for child in cache.nested)):
        raise ValueError("connected lookahead requires a flat cache with complete regional owners")
    # The original fork_operation_cache charge for these exact containers.
    coordinates = sum(map(len, columns))
    metadata = 1024 + 512 * coordinates
    total = metadata
    bindings = [cache.length, id(cache.signature), *(id(column) for column in columns)]
    parts = []

    def observe(value, page_kind=None):
        nonlocal total, coordinates
        coordinates += 1 + (len(value.pages) if page_kind is not None and type(value) is page_kind
                            and type(value.pages) is list else 0)
        if coordinates > _MAX_COORDINATES:
            raise ValueError("connected lookahead activity census exceeds its private scope")
        part = _part(value, page_kind)
        parts.append(part)
        total += part[0]

    # The same consumption order as the existing connected cache factory.
    for state in cache.temporal:
        if type(state) is not tuple or len(state) != 3:
            raise ValueError("connected lookahead requires complete temporal triples")
        bindings.append(id(state))
        for value in state:
            observe(value)
    for groups, kind in ((cache.workspace, _WorkspaceInferenceChunk), (cache.attention, _AttentionInferenceCache)):
        for group in groups:
            if type(group) is not list or len(group) > _MAX_COORDINATES - coordinates:
                raise ValueError("connected lookahead has an unknown regional cache group")
            bindings.extend((id(group), len(group)))
            for node in group:
                bindings.append(id(node))
                if kind is _AttentionInferenceCache and node is None:
                    coordinates += 1
                    continue
                if type(node) is not kind:
                    raise ValueError("connected lookahead has an unknown regional cache entry")
                if kind is _WorkspaceInferenceChunk:
                    for value in (node.queries, node.mass, node.weighted_values):
                        observe(value, SavedActivityTensor)
                else:
                    for value in (node.key, node.value):
                        observe(value, PagedTensorSequence)
    for value in cache.hidden_sum:
        observe(value)
    return metadata, total, tuple(bindings), tuple(parts)


def _retirement(error, result, cleanup, *, replaces=None):
    # Match the stock cache factory's exception/custody protocol.
    error.cache_fork_retirement_owner = result
    error.cache_fork_cleanup_error = cleanup
    if getattr(error, "retirement_owner", None) is replaces:
        error.retirement_owner = result
    if getattr(error, "cleanup_error", None) is None:
        error.cleanup_error = cleanup


def fork_mini_connected_lookahead_cache(cache, reserve) -> CacheFork:
    """Keep one genuine lease for exact raw copies; pages stay COW-owned."""
    census = _census(cache)
    metadata, total, _, parts = census
    result = CacheFork()
    leases = [None]  # Allocate the owner slot before the real receipt issues.
    remaining = total
    expected = iter(parts)

    def charge(size):
        nonlocal remaining
        if not 0 <= size <= remaining:
            raise ValueError(_CHANGED)
        remaining -= size

    def clone(value, page_kind=None):
        part = _part(value, page_kind)
        if next(expected, None) != part:
            raise ValueError(_CHANGED)
        if value is None:
            return None
        if type(value) is torch.Tensor:
            charge(part[0])
            return value.detach().clone()
        owned = result._unattached
        owned.append(None)
        try:
            owned[-1] = value.fork()
        except BaseException as error:
            owner = getattr(error, "retirement_owner", None)
            cleanup = getattr(error, "cleanup_error", None)
            # Only an already-refused *new* COW sibling can be adopted.
            # A source cursor error may name the original; never close it.
            if owner is not value and type(owner) is page_kind and owner.pager is value.pager and cleanup is not None:
                owned[-1] = owner
                _retirement(error, result, cleanup, replaces=owner)
            else:
                owned.pop()
            raise
        return owned[-1]

    try:
        leases[0] = reserve(total, "lookahead connected cache copy")
        result.leases = leases
        if _census(cache) != census:
            raise ValueError(_CHANGED)
        charge(metadata)
        temporal = [tuple(clone(value) for value in state) for state in cache.temporal]
        workspace = [[_WorkspaceInferenceChunk(*(clone(value, SavedActivityTensor)
            for value in (node.queries, node.mass, node.weighted_values))) for node in group] for group in cache.workspace]
        attention = [[None if node is None else _AttentionInferenceCache(
            clone(node.key, PagedTensorSequence), clone(node.value, PagedTensorSequence))
            for node in group] for group in cache.attention]
        result.cache = _ConnectedInferenceCache(cache.length, cache.signature, workspace, attention,
            temporal, [clone(value) for value in cache.hidden_sum], [None for _ in cache.nested])
        result._unattached.clear()
        if remaining or next(expected, None) is not None or _census(cache) != census:
            raise ValueError(_CHANGED)
        leases[0].mark_allocated(total)
        return result
    except BaseException as error:
        if getattr(error, "cache_fork_retirement_owner", None) is result:
            raise  # Don't immediately retry an unacknowledged original sibling.
        try:
            result.close()
        except BaseException as cleanup:
            _retirement(error, result, cleanup)
            raise error from cleanup
        raise
