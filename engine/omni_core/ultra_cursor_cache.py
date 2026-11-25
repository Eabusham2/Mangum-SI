"""Owned Ultra cache COW and one exact cursor cortical transport alias.

The alias is not a second learned/activity owner or a saved authority. The
typed cursor carries the retained activity once; its independently owned cache
containers point at that same activity and regain the pointer only after a
verified restore. Live/private capture never rewrites the caller's cache.
"""
from __future__ import annotations


ALIAS = "_ultra_cortical_activity"


def signature_source(value, *, depth=0):
    """Closed observation of the derived, process-local cache signature.

    Existing cache codecs deliberately omit this field and recompute it only
    after verified bind. Its actual memory/parameter identity includes typed
    device/dtype atoms; only this declared field accepts those exact atoms.
    """
    import torch
    if depth > 96: raise ValueError("Ultra derived cache signature is too deeply nested")
    kind = type(value)
    if value is None or kind in (str, bool, int, float): return value
    if kind is torch.device: return ("torch-device", value.type, value.index)
    if kind is torch.dtype: return ("torch-dtype", str(value))
    if kind is tuple: return tuple(signature_source(item, depth=depth + 1) for item in value)
    raise ValueError("Ultra derived cache signature has an unknown typed atom")


def _types():
    from .model import _DecoderInferenceCache, _WorkspaceInferenceChunk, _AttentionInferenceCache
    from .connected_regions import _ConnectedInferenceCache
    return _DecoderInferenceCache, _ConnectedInferenceCache, _WorkspaceInferenceChunk, _AttentionInferenceCache


def cache_nodes(cache, *, root=None):
    import torch
    ordinary, connected, _workspace, _attention = _types()
    from .model import OmniDecoder
    from .connected_regions import ConnectedOmniDecoder
    stack, seen = [(cache, root)], set()
    while stack:
        node, owner = stack.pop()
        if node is None: continue
        if type(node) not in (ordinary, connected) or id(node) in seen:
            raise ValueError("Ultra cursor cache has an opaque, cyclic or shared mutable container")
        seen.add(id(node))
        fields = set(type(node).__dataclass_fields__)
        extra = {ALIAS} if ALIAS in vars(node) else set()
        if set(vars(node)) != fields | extra:
            raise ValueError("Ultra cursor cache has unknown or missing declared fields")
        if owner is not None:
            expected = connected if type(owner) is ConnectedOmniDecoder else ordinary if type(owner) is OmniDecoder else None
            if type(node) is not expected:
                raise ValueError("Ultra cursor cache tree differs from its actual decoder owner")
            if type(node) is ordinary and (len(node.attention) != len(owner.blocks)
                    or type(node.hidden_sum) is not torch.Tensor or node.hidden_sum.ndim != 2
                    or node.hidden_sum.shape[1] != owner.config.d_model):
                raise ValueError("Ultra cursor cache changed its original decoder geometry")
        yield node
        if type(node) is connected:
            if not len(node.workspace) == len(node.attention) == len(node.temporal) == len(node.hidden_sum) == len(node.nested):
                raise ValueError("Ultra connected cursor cache omitted a registered region")
            if owner is not None and len(node.nested) != len(owner.regions):
                raise ValueError("Ultra connected cache tree differs from its actual registered regions")
            for index in range(len(node.nested) - 1, -1, -1):
                child = node.nested[index]
                child_owner = None if owner is None else owner.regions[index].decoder
                if child_owner is not None and ((type(child_owner) is ConnectedOmniDecoder) != (child is not None)):
                    raise ValueError("Ultra connected cache omitted or invented a nested source owner")
                stack.append((child, child_owner))


def require_cache_activity(cache, activity, *, allow_missing=True):
    from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
    if type(activity) not in (UltraGenerationActivity, UltraGenerationActivityState):
        raise ValueError("Ultra cache transport needs its exact cursor activity")
    root = activity.root() if type(activity) is UltraGenerationActivity else None
    for node in cache_nodes(cache, root=root):
        if ALIAS in vars(node):
            value = vars(node)[ALIAS]
            if type(value) is not UltraGenerationActivity or value is not activity or value._closed:
                raise ValueError("Ultra cache transport alias belongs to another cursor or source frontier")
        elif not allow_missing:
            raise ValueError("Ultra cursor cache lost its declared activity transport alias")


def bind_cache_activity(cache, activity):
    """Callback-free derived-pointer binding, only on an already owned cache."""
    from .ultra_native_cortical_runtime import UltraGenerationActivity
    if type(activity) is not UltraGenerationActivity or activity._closed or activity.root() is None:
        raise ValueError("verified Ultra cache needs its actual live retained activity")
    nodes = tuple(cache_nodes(cache, root=activity.root()))
    require_cache_activity(cache, activity)
    for node in nodes: vars(node)[ALIAS] = activity


class _Admission:
    """Adapt exact ResourceHooks leases to the existing CacheFork callbacks."""
    def __init__(self, lease): self.lease = lease
    def mark_allocated(self, size):
        native = getattr(self.lease, "token", None)
        marker = getattr(native, "mark_allocated", None)
        if callable(marker): marker(size)
    def release(self): self.lease.release()


class _CaptureCleanup:
    """Retain every partial pin/lease even if the shared COW helper refuses."""
    def __init__(self): self.fork, self.pages, self.admissions = None, [], []
    def release(self):
        if self.fork is not None:
            self.fork.close(); self.fork = None
        while self.pages:
            self.pages[-1].close(); self.pages.pop()
        while self.admissions:
            self.admissions[-1].release(); self.admissions.pop()


def capture_cache(cache, original, retained):
    """COW snapshot after actual activity capture, never a live-cache rebind."""
    if cache is None: return None
    from .ultra_native_cortical_runtime import UltraGenerationActivity
    if (type(original) is not UltraGenerationActivity or type(retained) is not UltraGenerationActivity
            or original._closed or retained._closed or original.root() is None or retained.root() is not original.root()
            or original.invocation_id != retained.invocation_id or original.branch_id != retained.branch_id
            or original.source_prefix != retained.source_prefix or original.source_namespace != retained.source_namespace
            or original.pending != retained.pending):
        raise ValueError("Ultra cache capture lost its actual retained invocation/source")
    if retained is not original and (retained._origin is None or retained._origin[0]() is not original
            or retained._origin[1] != original._revision):
        raise ValueError("Ultra private cursor activity was not forked from this exact source frontier")
    require_cache_activity(cache, original)
    from .cached_operation_snapshot import fork_operation_cache
    from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
    from .ultra_execution_sources import fingerprint
    from .ultra_app_activity import native_module_activity_scope
    import torch
    ordinary, connected, workspace, attention = _types()
    resources = retained.resources
    cleanup = _CaptureCleanup()
    def admit(size):
        lease = _Admission(resources.acquire(size, "Ultra retained cursor cache COW metadata/activity"))
        cleanup.admissions.append(lease)
        return lease
    def activity(value):
        if type(value) not in (PagedTensorSequence, SavedActivityTensor): return None
        result = value.fork()
        cleanup.pages.append(result)
        return result
    def tensor(value):
        if type(value) is not torch.Tensor:
            raise ValueError("Ultra cursor cache has an undeclared raw activity type")
        size = value.numel() * value.element_size()
        lease = admit(size)
        try:
            copied = value.detach().clone()
            lease.mark_allocated(size)
            return copied, lease
        except BaseException:
            lease.release()
            raise
    with original._transition("cursor-cache-capture"):
        before = fingerprint(cache, gpu_metadata_only=True)
        try:
            with native_module_activity_scope(original.root()):
                fork = fork_operation_cache(cache,
                    kind=lambda node: "ordinary" if type(node) is ordinary else "connected" if type(node) is connected else None,
                    activity=activity, tensor=tensor, workspace=workspace, attention=attention,
                    ordinary=ordinary, connected=connected, reserve_metadata=admit)
            cleanup.fork = fork
            if before != fingerprint(cache, gpu_metadata_only=True):
                raise RuntimeError("Ultra live cache changed through retained-cursor COW admission")
            require_cache_activity(cache, original)
            bind_cache_activity(fork.cache, retained)
            # Same lifetime boundary as CacheFork.take(), but keep its cache
            # reachable until EVERY admission-release acknowledgement succeeds.
            # A failed take must not orphan the private page pins/charges.
            while cleanup.admissions:
                cleanup.admissions[-1].release(); cleanup.admissions.pop()
            fork.leases.clear()
            result, fork.cache, fork.closed = fork.cache, None, True
            cleanup.fork, cleanup.pages = None, []
            return result
        except BaseException as operation:
            try: cleanup.release()
            except BaseException as cause:
                from .ultra_temporal import UltraTemporalCleanupError
                controls = next(iter(original.regions.values())).control_owner
                with controls._lock: controls._queue(cleanup, cleanup)
                error = UltraTemporalCleanupError(controls.pending_retirements, committed=False)
                error.retirement_owner, error.operation_error = controls, operation
                raise error from cause
            raise


__all__ = ["ALIAS", "capture_cache", "require_cache_activity", "bind_cache_activity", "signature_source"]
