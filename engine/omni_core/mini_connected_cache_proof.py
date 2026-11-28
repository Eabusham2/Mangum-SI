"""Read-only CPU cache witnesses for Connected Mini's ordinary append."""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from math import prod

import torch

from .working_attention_paging import (PagedTensorSequence, SavedActivityTensor, WorkingAttentionPager,
    _ActivityPage, attention_tile_bytes)


_MAX_PAGES = 4096
_MAX_VIEWS = 1024
_MAX_PROOF_BYTES = 32 * 1024 * 1024


def _cache_pagers(decoder):
    from .mini_connected_decoder import MiniConnectedDecoder, _REGIONAL_HOSTS, require_mini_connected_hosts
    from .mini_native_forest import _ISSUED
    from .offload import ResourcePolicy

    binding = _REGIONAL_HOSTS.get(decoder) if type(decoder) is MiniConnectedDecoder else None
    if binding is None or decoder.mini_descriptor_sha256 != binding[0]:
        raise ValueError("Connected Mini append needs its issued original decoder")
    descriptor, links, _ = binding
    hosts = require_mini_connected_hosts(decoder, links, {"sha256": descriptor})
    root = decoder.working_attention_pager
    forests = tuple(_ISSUED.get(host.forest) for host in hosts)
    if any(forest is None or host.forest._closed or forest.weights is not host.memory.pager
            for forest, host in zip(forests, hosts, strict=True)):
        raise ValueError("Connected Mini append lost its issued regional forest")
    leaves = tuple(forest.working for forest in forests)
    pagers = (root, *leaves)
    policy = decoder.native_core_pager.shared_resource_policy
    if (not 2 <= len(hosts) <= 8 or len(set(pagers)) != len(pagers) or decoder._working_pager() is not root
            or type(policy) is not ResourcePolicy or policy.execution_device not in (None, "cpu")
            or any(type(pager) is not WorkingAttentionPager or pager.resource_policy is not policy
                or pager.compute_device.type != "cpu" for pager in pagers)
            or any(region.decoder._working_pager() is not leaf for region, leaf in zip(decoder.regions, leaves, strict=True))):
        raise ValueError("Connected Mini cache lost its exact original CPU pagers and payer")
    return pagers, policy


def _tensor(value, shape):
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype is not torch.float32
            or value.layout != torch.strided or value.requires_grad or not value.is_contiguous()
            or value.is_neg() or value.is_conj() or tuple(value.shape) != shape):
        raise ValueError("Connected Mini cache contains foreign or unsupported CPU activity")
    return value


def _tensor_bits(value, shape):
    flat = _tensor(value, shape).detach().reshape(-1)
    if flat.numel() and flat.stride(0) != 1:
        raise ValueError("Connected Mini cache cannot borrow a strided byte view")
    return shape, sha256(memoryview(flat.view(torch.uint8).numpy())).digest()


def _append_page_cost(attention, root, heads, width, page_count, limit, tail):
    """Physical page/tile upper envelope; not a token offset or a speed claim."""
    q, k = max(1, int(attention.query_chunk_tokens)), max(1, int(attention.key_chunk_tokens))
    while attention_tile_bytes(1, heads, width, q, k) > root.device_tile_budget_bytes:
        if q == k == 1:
            raise ValueError("Connected Mini append cannot hold one attention cell")
        if q >= k and q > 1:
            q //= 2
        else:
            k //= 2
    hot = heads in (4, 8) and width == 64 and 16 <= tail < 256
    phase = "new" if tail == limit else "hot" if hot else "coalesce"
    next_length = (page_count - 1) * limit + tail + 1
    next_pages = page_count + (phase == "new")
    key_tiles = (next_length + k - 1) // k
    return phase, page_count, next_pages, q, k, key_tiles, min(next_pages * limit, key_tiles * k)


def _owned_page(pager, identifier, seen, *, retained):
    page = pager._pages.get(identifier) if type(identifier) is str else None
    if (type(page) is not _ActivityPage or identifier in seen or identifier not in pager._hot
            or page.identifier != identifier or page.references != 1 or page.retiring or page.retire_unreturned
            or page.unlink_confirmed or page.path is not None or page.backing is not None or page.quota_lease is not None
            or page.capacity is not None or page.split_predecessor is not None or page.retained_context is not retained
            or page.dtype is not torch.float32 or page.size != 4 * prod(page.shape)):
        raise ValueError("Connected Mini append needs mutually exclusive resident CPU cache pages")
    _tensor(page.tensor, page.shape)
    seen.add(identifier)
    return page


def connected_cached_receipt(decoder, cache, *, contents=False):
    """Return (bounded demand class, optional exact bytes receipt), retaining no pages.

    The original decoder's root or the originating leaf pager may own each
    view. Competing owners, cold or placed data and unsettled cleanup refuse.
    The caller separately owns its cursor, cue, source signature and sampler.
    """
    from .connected_regions import _ConnectedInferenceCache
    from .model import _AttentionInferenceCache, _WorkspaceInferenceChunk

    pagers, policy = _cache_pagers(decoder)
    n = len(decoder.regions)
    if (type(contents) is not bool or type(cache) is not _ConnectedInferenceCache or type(cache.length) is not int
            or not 1 <= cache.length <= decoder.config.max_seq_len or cache.signature is None
            or any(type(group) is not list or len(group) != n for group in
                (cache.workspace, cache.attention, cache.temporal, cache.hidden_sum, cache.nested))
            or any(item is not None for item in cache.nested)
            or any(type(group) is not list for group in (*cache.workspace, *cache.attention))):
        raise ValueError("Connected Mini append requires the actual nonnested inference cohort")
    view_count = 3 * sum(map(len, cache.workspace)) + 2 * sum(map(len, cache.attention)) + 4 * n
    page_cap = sum(len(pager._pages) for pager in pagers)
    if not 1 <= page_cap <= _MAX_PAGES or view_count > _MAX_VIEWS:
        raise ValueError("Connected Mini cache exceeds the bounded receipt inventory")
    reserve = (policy.reserve_ram(65536 + 768 * (page_cap + view_count),
        "Connected Mini private exact append page proof", _optional_coalesced=True) if contents else nullcontext())
    with reserve, ExitStack() as locks:
        # A coherent cohort census, not a sequence of independent, racy
        # per-pager snapshots. No allocator callback while these locks hold.
        for pager in sorted(pagers, key=id):
            locks.enter_context(pager._state_lock)
        if (sum(len(pager._pages) for pager in pagers) > page_cap or any(
                pager._closed or pager._closing or pager._pressure_migration_active or pager._cold_reclaim_active
                or pager._migration_pins or pager._fixed_read_pins or pager._fixed_write_pins
                or pager._deferred_activity_readers is not None or pager._cold_unreturned_pages
                or pager._allocated_spill_bytes or pager._spill_bytes or pager._owned_spill_leases
                or pager._device_resident_bytes or pager._retained_context_pools for pager in pagers)):
            raise ValueError("Connected Mini append cannot borrow spilled, competing or unsettled pager state")
        if contents and sum(pager._resident_bytes for pager in pagers) > _MAX_PROOF_BYTES:
            raise ValueError("Connected Mini cache exceeds the bounded exact byte proof")
        root, slots = pagers[0], {pager: index for index, pager in enumerate(pagers)}
        seen = [set() for _ in pagers]
        headroom = [0] * len(pagers)

        def inventory(value, leaf, *, retained):
            pager = value.pager
            if (pager not in (root, leaf) or value._closed or getattr(value, "_close_active", False)
                    or getattr(value, "_close_pending", False) or getattr(value, "_tail_retirement_pending", False)
                    or getattr(value, "_fork_meta_lease", None) is not None or type(value.pages) is not list
                    or not 1 <= len(value.pages) <= page_cap):
                raise ValueError("Connected Mini cache view has changed its exact root or leaf owner")
            slot = slots[pager]
            pages = tuple(_owned_page(pager, identifier, seen[slot], retained=retained) for identifier in value.pages)
            bits = tuple(page[1:] for page in pager.content_signatures(value.pages)) if contents else None
            return slot, pages, bits

        classes, proofs = [], []
        for index, ((region, leaf), width) in enumerate(zip(zip(decoder.regions, pagers[1:], strict=True), decoder.widths, strict=True)):
            regional = region.decoder
            workspace = regional.global_workspace
            chunks, pairs = cache.workspace[index], cache.attention[index]
            stride = max(1, int(workspace.query_chunk_slots))
            if (not chunks or len(chunks) != (workspace.slots + stride - 1) // stride
                    or not pairs or len(pairs) != len(regional.blocks)):
                raise ValueError("Connected Mini lost its original workspace or attention grid")
            chunk_shapes, chunk_bits = [], []
            for chunk_index, chunk in enumerate(chunks):
                if type(chunk) is not _WorkspaceInferenceChunk:
                    raise ValueError("Connected Mini cache has a foreign workspace container")
                count = min(stride, workspace.slots - chunk_index * stride)
                for value, shape in zip((chunk.queries, chunk.mass, chunk.weighted_values),
                        ((count, width), (1, count), (1, count, width)), strict=True):
                    if (type(value) is not SavedActivityTensor or value.shape != shape or value.dtype is not torch.float32
                            or value.device.type != "cpu" or value.element_size != 4 or value.numel != prod(shape)
                            or value._restore_image is not None):
                        raise ValueError("Connected Mini workspace lost its resident native activity")
                    slot, pages, bits = inventory(value, leaf, retained=False)
                    size = sum(page.size for page in pages)
                    if size != 4 * prod(shape) or any(len(page.shape) != 1 or page.size <= 0 for page in pages):
                        raise ValueError("Connected Mini workspace pages do not cover their exact activity")
                    # Replacements are produced by the stock root step even
                    # when its pre-append values came from the original leaf.
                    headroom[0] += size
                    chunk_shapes.append((slot, shape, tuple(page.size for page in pages)))
                    if contents: chunk_bits.append((shape, bits))
            pair_shapes, pair_bits = [], []
            for block, pair in zip(regional.blocks, pairs, strict=True):
                if type(pair) is not _AttentionInferenceCache or type(pair.key) is not PagedTensorSequence or type(pair.value) is not PagedTensorSequence:
                    raise ValueError("Connected Mini cache has a foreign attention container")
                attention = block.attention
                heads, head_dim = attention.n_heads, attention.head_dim
                row_shape = (1, heads, head_dim)
                row_bytes = 4 * prod(row_shape)
                shape = (1, heads, cache.length, head_dim)
                geometry = None
                for value in (pair.key, pair.value):
                    if (value._has_split_layout or value._fixed_writer or type(value._fixed_tail) is not bool
                            or getattr(value, "_split_readers", 0) or getattr(value, "_unretired_staged", None)
                            or value.axis != 2 or value.dtype is not torch.float32 or value._retained_context is not True
                            or type(value.ends) is not list or type(value._page_tokens) is not int):
                        raise ValueError("Connected Mini attention lost its stock resident append layout")
                    slot, pages, bits = inventory(value, leaf, retained=True)
                    limit = value._page_tokens
                    if (value.shape != shape or len(pages) != len(value.ends)
                            or limit != min(value.pager.page_tokens, max(1, value.pager.device_tile_budget_bytes // (4 * row_bytes)))):
                        raise ValueError("Connected Mini attention changed its exact page geometry")
                    previous = 0
                    for page_index, (end, page) in enumerate(zip(value.ends, pages, strict=True)):
                        rows = end - previous if type(end) is int else 0
                        if (not 1 <= rows <= limit or page_index + 1 < len(pages) and rows != limit
                                or page.shape != (rows, *row_shape) or page.size != rows * row_bytes):
                            raise ValueError("Connected Mini attention pages have invalid coverage")
                        previous = end
                    if previous != cache.length:
                        raise ValueError("Connected Mini attention lost its exact token frontier")
                    # A resident canonical sequence may carry the stock
                    # fixed-tail option, but no page may own a fixed extent.
                    cost = (slot, row_shape, row_bytes, limit, _append_page_cost(attention, root, heads, head_dim,
                        len(pages), limit, rows))
                    if geometry is not None and cost != geometry:
                        raise ValueError("Connected Mini K/V do not share their exact resident append class")
                    geometry = cost
                    headroom[slot] += limit * row_bytes
                    if contents: pair_bits.append((shape, tuple(value.ends), bits))
                pair_shapes.append(geometry)
            temporal = cache.temporal[index]
            if type(temporal) is not tuple or len(temporal) != 3:
                raise ValueError("Connected Mini cache lost its exact regional recurrence")
            activities = (*temporal, cache.hidden_sum[index])
            shapes = ((1, region.config.idea_dim), (1, region.router.neurons), (1, region.router.neurons), (1, width))
            if contents:
                proofs.append((tuple(chunk_bits), tuple(pair_bits), tuple(_tensor_bits(value, shape)
                    for value, shape in zip(activities, shapes, strict=True))))
            else:
                for value, shape in zip(activities, shapes, strict=True): _tensor(value, shape)
            classes.append((tuple(chunk_shapes), tuple(pair_shapes), shapes))
        if any(len(owned) != len(pager._pages) or len(owned) != len(pager._hot) for owned, pager in zip(seen, pagers, strict=True)):
            raise ValueError("Connected Mini append cannot borrow unrelated live cache pages")
        appendable = (cache.length < decoder.config.max_seq_len and all(
            pager.resident_budget_bytes - pager._resident_bytes >= extra for pager, extra in zip(pagers, headroom, strict=True)))
        demand = (tuple(len(owned) for owned in seen), tuple(headroom), tuple(classes)) if appendable else None
        return demand, (cache.length, tuple(proofs)) if contents else None
