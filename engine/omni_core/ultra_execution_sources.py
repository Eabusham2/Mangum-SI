"""Closed native-cursor source inventory and bounded exact byte signatures.

Only the actual declared cursor/cache/activity protocols are traversed. No
attribute crawler, model, process RNG, token replay or source reconstruction
is used. A prepared GPU Family supplies canonical bytes; CPU and cold-page
signatures require no resource callback at the final parent CAS.
"""
from __future__ import annotations

import hashlib
import math

import torch

from .generation_cursor import NativeGenerationCursor
from .best_work_frontier import NativeSearchCursor
from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
from .ultra_working_continuation import _activity_tensor_leaves, _activity_signature, _capsule_leaves


def _fields(value):
    from .chat_finalization import NativeChatFinalizationCursor
    if type(value) is NativeChatFinalizationCursor:
        return tuple(value.record().items())
    from .standard_connected_runtime import ConnectedStandardActivity, ConnectedStandardActivityImage, activity_source_fields
    if type(value) in (ConnectedStandardActivity, ConnectedStandardActivityImage):
        return tuple(activity_source_fields(value).items())
    from .standard_regional_generation import (StandardGenerationActivity, StandardGenerationActivityImage,
        standard_activity_source_fields)
    if type(value) in (StandardGenerationActivity, StandardGenerationActivityImage):
        return tuple(standard_activity_source_fields(value).items())
    from .model import _DecoderInferenceCache, _AttentionInferenceCache, _WorkspaceInferenceChunk
    from .connected_regions import _ConnectedInferenceCache
    kind = type(value)
    if kind in (NativeGenerationCursor, NativeSearchCursor, _DecoderInferenceCache,
            _AttentionInferenceCache, _WorkspaceInferenceChunk, _ConnectedInferenceCache):
        names = tuple(kind.__dataclass_fields__)
        optional = ("ultra_activity",) if kind is NativeGenerationCursor and "ultra_activity" in value.__dict__ else ()
        if kind is NativeGenerationCursor and "standard_activity" in value.__dict__:
            if optional or type(value.standard_activity) not in (StandardGenerationActivity, StandardGenerationActivityImage):
                raise ValueError("native cursor has conflicting or untyped Standard activity")
            optional = ("standard_activity",)
        if kind is NativeGenerationCursor and "connected_standard_activity" in value.__dict__:
            if optional or type(value.connected_standard_activity) not in (ConnectedStandardActivity, ConnectedStandardActivityImage):
                raise ValueError("native cursor has conflicting or foreign connected Standard activity")
            optional = ("connected_standard_activity",)
        if kind is NativeGenerationCursor and optional == ("ultra_activity",):
            from .ultra_cursor_cache import require_cache_activity
            require_cache_activity(value.cache, value.ultra_activity)
        if kind in (_DecoderInferenceCache, _ConnectedInferenceCache) and "_ultra_cortical_activity" in vars(value):
            if type(value._ultra_cortical_activity) is not UltraGenerationActivity or value._ultra_cortical_activity._closed:
                raise ValueError("native cache has an invalid Ultra activity transport alias")
            optional = ("_ultra_cortical_activity",)
        if set(value.__dict__) != set((*names, *optional)):
            raise ValueError("native execution source has unknown or missing declared cursor/cache fields")
        if kind in (_DecoderInferenceCache, _ConnectedInferenceCache):
            from .ultra_cursor_cache import signature_source
            return tuple((name, signature_source(value.signature) if name == "signature" else getattr(value, name))
                for name in (*names, *optional))
        return tuple((name, getattr(value, name)) for name in (*names, *optional))
    return None


def tensor_leaves(value, *, path=("execution",), active=None, depth=0):
    """Callback-free original Tensor addresses, including hot retained pages."""
    if depth > 96: raise ValueError("native execution source nesting exceeds its closed protocol")
    kind = type(value)
    if kind is torch.Tensor:
        yield path, value
        return
    if value is None or kind in (str, bool, int, float): return
    active = set() if active is None else active
    if id(value) in active: raise ValueError("native execution source is cyclic")
    active.add(id(value))
    try:
        if kind is UltraGenerationActivity:
            for name, tensor in _activity_tensor_leaves(value): yield (*path, "activity", *name), tensor
            return
        if kind is UltraGenerationActivityState:
            yield from _capsule_leaves(value, (*path, "activity"), depth)
            return
        if kind in (PagedTensorSequence, SavedActivityTensor):
            if value._closed: raise ValueError("native execution source page owner was closed")
            with value.pager._state_lock:
                for identifier in value.pages:
                    page = value.pager._pages[identifier]
                    if page.tensor is not None: yield (*path, "page", identifier), page.tensor
            return
        fields = _fields(value)
        if fields is not None:
            for name, child in fields:
                yield from tensor_leaves(child, path=(*path, name), active=active, depth=depth + 1)
            return
        if kind is dict:
            for name, child in value.items():
                if type(name) is not str: raise ValueError("execution source dictionaries require textual keys")
                yield from tensor_leaves(child, path=(*path, name), active=active, depth=depth + 1)
            return
        if kind in (tuple, list, set):
            for index, child in enumerate(value):
                yield from tensor_leaves(child, path=(*path, str(index)), active=active, depth=depth + 1)
            return
        if _recall_kind(value): return  # A typed SQL source has no Tensor leaf.
        raise ValueError("native execution has an unmapped source type: " + kind.__name__)
    finally: active.remove(id(value))


def _recall_kind(value):
    from .paged_recurrent_spreading import PagedRecalledAssemblies
    from .execution_state_codec import SuspendedRecallView
    from .recall_views import RecalledIdSequence
    return type(value) in (PagedRecalledAssemblies, SuspendedRecallView, RecalledIdSequence)


def _recall_signature(value):
    from .recall_views import RecalledIdSequence
    if type(value) is RecalledIdSequence:
        return ("ids", id(value), value.prefix, value.excluded_position, _recall_signature(value.recalled))
    if not _recall_kind(value): raise ValueError("native recall source has another closed protocol")
    pin = getattr(value, "_reader_pin", None)
    if pin is not None and pin.closed: raise ValueError("native recall source reader was retired")
    state, digest, count = value.state, hashlib.sha256(), 0
    # Position is the primary key, so this is indexed chronology, not an
    # unbounded SQLite temp sort or a copied Python result set.
    for position, identifier, size in state.connection.execute("SELECT position,assembly_id,LENGTH(CAST(payload AS BLOB)) FROM recalled ORDER BY position"):
        if position != count or type(identifier) is not str or type(size) is not int or size < 0:
            raise ValueError("native recall source changed its exact chronology")
        digest.update(repr((position, identifier, size)).encode("utf-8"))
        for start in range(0, size, 65536):
            part = state.connection.execute("SELECT SUBSTR(CAST(payload AS BLOB),?,?) FROM recalled WHERE position=?",
                (start + 1, min(65536, size - start), position)).fetchone()
            if part is None or type(part[0]) is not bytes or len(part[0]) != min(65536, size - start):
                raise ValueError("native recall source payload coverage changed")
            digest.update(part[0])
        count += 1
    if count != state.recalled_count: raise ValueError("native recall source count changed")
    return "recall", id(value), count, digest.hexdigest()


def fingerprint(value, *, device_read=None, gpu_metadata_only=False):
    """Incremental closed-tree digest; no whole cache/tensor/JSON clone."""
    active = set()
    def visit(item, depth=0):
        if depth > 96: raise ValueError("execution source exceeds its closed nesting protocol")
        kind, digest = type(item), hashlib.sha256()
        digest.update(kind.__name__.encode("ascii")); digest.update(b":")
        def child(value): digest.update(visit(value, depth + 1))
        if item is None or kind in (bool, int):
            if kind is int and item.bit_length() > 4096: raise ValueError("execution scalar exceeds its closed numeric protocol")
            digest.update(str(item).encode("ascii"))
        elif kind is float:
            if not math.isfinite(item): raise ValueError("execution metadata must be finite")
            digest.update(item.hex().encode("ascii"))
        elif kind is str:
            digest.update(str(len(item)).encode("ascii")); digest.update(b":")
            for start in range(0, len(item), 4096): digest.update(item[start:start + 4096].encode("utf-8"))
        elif kind is torch.Tensor:
            child((id(item), item._version, str(item.dtype), str(item.device), tuple(item.shape),
                tuple(item.stride()), item.storage_offset(), item.untyped_storage()._cdata))
            if item.device.type == "cpu":
                if item.is_conj() or item.is_neg():
                    raise ValueError("canonical CPU execution source is not a contiguous byte view")
                if not item.is_contiguous():
                    # Connected leaves retain REAL split/window views. Only
                    # an already prepared exact reader may walk their logical
                    # strided bytes; no contiguous clone, new readback grant,
                    # callback/caller-dictionary authority or default fallback.
                    from .standard_regional_tensor_read import StandardRegionalTensorReader
                    from .chat_finalization_tensor_reader import FinalizationSourceReader
                    if type(device_read) not in (StandardRegionalTensorReader, FinalizationSourceReader):
                        raise ValueError("strided CPU execution source requires its actual prepared byte reader")
                    digest.update(device_read.digest(item).encode("ascii"))
                else:
                    raw = item.detach().reshape(-1).view(torch.uint8)
                    for start in range(0, raw.numel(), 65536): digest.update(raw[start:start + 65536].numpy().tobytes())
            elif not gpu_metadata_only:
                if device_read is None: raise ValueError("GPU execution fingerprint needs its exact prepared source family")
                digest.update(device_read.digest(item).encode("ascii"))
        else:
            if id(item) in active: raise ValueError("native execution source is cyclic")
            active.add(id(item))
            try:
                if kind is UltraGenerationActivity:
                    if gpu_metadata_only:
                        # Original GPU storages are already frozen; before
                        # first admission observe the exact metadata closure.
                        child((id(item), item._revision, item.invocation_id, item.branch_id,
                            item.source_prefix, item.source_namespace, item.pending,
                            tuple((key, session.frontier, session.exact_ids, session.observation_ids,
                                session.internal_cycle, session.cycle_origin, session.cursor._signature(),
                                None if session.history is None else tuple(session.history.keys.items()))
                                for key, session in item.sessions.items())))
                        for path, tensor in _activity_tensor_leaves(item): child((path, tensor))
                        for session in item.sessions.values():
                            if session.history is not None and session.history.sequence is not None:
                                child(session.history.sequence)
                    else: child(_activity_signature(item, device_read=device_read))
                elif kind is UltraGenerationActivityState:
                    if item.state is None: raise ValueError("execution activity capsule was closed")
                    child(item.state)
                elif kind in (PagedTensorSequence, SavedActivityTensor):
                    if item._closed: raise ValueError("execution page source was closed")
                    child((id(item), tuple(item.shape), str(item.dtype), tuple(item.pages),
                        tuple(item.ends) if kind is PagedTensorSequence else str(item.device)))
                    if gpu_metadata_only:
                        for path, tensor in tensor_leaves(item): child((path, tensor))
                        # Cold/CPU bytes are already directly readable before
                        # first admission. Only actual GPU storage is deferred
                        # until the prepared workspace exists.
                        with item.pager._state_lock:
                            for identifier in item.pages:
                                page = item.pager._pages[identifier]
                                child((identifier, page.shape, str(page.dtype), page.size, page.digest,
                                    None if page.path is None else str(page.path)))
                                if page.tensor is None or page.tensor.device.type == "cpu":
                                    child(item.pager.content_signatures((identifier,)))
                    else: child(item.pager.content_signatures(item.pages, device_read=device_read))
                else:
                    fields = _fields(item)
                    if fields is not None:
                        for name, value in fields: child(name); child(value)
                    elif kind is dict:
                        for name, value in item.items():
                            if type(name) is not str: raise ValueError("execution dictionaries require text keys")
                            child(name); child(value)
                    elif kind in (tuple, list):
                        for value in item: child(value)
                    elif kind is set:
                        # This is the exact set iteration used by the wire
                        # writer. Do not allocate a full sorting/list master
                        # or impose a response-length-derived node limit.
                        for value in item: digest.update(visit(value, depth + 1))
                    elif _recall_kind(item): child(_recall_signature(item))
                    else: raise ValueError("Ultra continuation has an unmapped exact cursor field: " + kind.__name__)
            finally: active.remove(id(item))
        return digest.digest()
    return visit(value).hex()


__all__ = ["tensor_leaves", "fingerprint"]
