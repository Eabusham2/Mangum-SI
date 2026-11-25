"""Authenticated, unpublished MPS placement of canonical accepted activity.

The Store decoder remains CPU-only. Its original implementation seal is
verified against the actual target MPS domain BEFORE uploading any accepted
leaf; existing bind_verified then verifies that same seal again against the
actual placed cursor. No CPU execution or seal relabel is used as a bridge.
Paged histories retain their existing bounded CPU/cold page reader.
"""
from __future__ import annotations

import hashlib
import math
from contextlib import nullcontext

import torch

from .ultra_app_activity import native_module_activity_scope
from .ultra_device_activity import current_device_activity
from .ultra_native_cortical_runtime import UltraGenerationActivityState
from .ultra_temporal import UltraTemporalPause
from .ultra_working_state import StagedWorkingState, _metadata_size
from .working_attention_paging import PagedTensorSequence, WorkingAttentionCancelled


_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.int8, torch.uint8,
    torch.int16, torch.int32, torch.int64, torch.bool}


def _preserve_placement_stop(operation, cleanup, placement):
    if (isinstance(operation, (InterruptedError, WorkingAttentionCancelled))
            and getattr(cleanup, "retirement_owner", None) is placement):
        # The failed cleanup still owns the exact outstanding resources.
        # Retain that owner for retry without changing the operation's Stop.
        operation.cleanup_error = cleanup
        operation.cleanup_retirement_owner = placement
        if getattr(operation, "retirement_owner", None) is None:
            operation.retirement_owner = placement
        raise operation from cleanup


def _source_signature(value):
    """Bounded raw source seal, using the held CPU decode/read window.

    Canonical decode leaves are contiguous. Unlike Tensor._version alone,
    hashing their real bytes also detects NumPy/data alias writes in resource
    callbacks. No full floating mirror or whole encoded JSON is produced.
    """
    digest = hashlib.sha256()
    tensors = 0
    def field(data):
        digest.update(str(len(data)).encode("ascii")); digest.update(b":"); digest.update(data)
    def visit(item, depth=0):
        nonlocal tensors
        if depth > 96: raise ValueError("accepted target source exceeds its typed nesting limit")
        kind = type(item)
        field(kind.__name__.encode("ascii"))
        if kind is torch.Tensor:
            tensors += 1
            if tensors > 4096: raise UltraTemporalPause("accepted device placement exceeds its bounded source-leaf inventory")
            if (item.device.type != "cpu" or item.layout != torch.strided or item.dtype not in _DTYPES
                    or not item.is_contiguous() or item.is_conj() or item.is_neg()):
                raise ValueError("accepted MPS placement requires exact supported canonical CPU tensors")
            field(str((id(item), item.untyped_storage()._cdata, tuple(item.shape), str(item.dtype), item._version)).encode("ascii"))
            raw = item.detach().reshape(-1).view(torch.uint8)
            for start in range(0, raw.numel(), 65536): field(raw[start:start + 65536].numpy().tobytes())
        elif kind is UltraGenerationActivityState:
            if item.state is None: raise RuntimeError("accepted target source capsule was closed")
            visit(item.state, depth + 1)
        elif kind is PagedTensorSequence:
            if item._closed: raise RuntimeError("accepted target history was closed")
            visit((id(item), tuple(item.shape), str(item.dtype), item.axis, tuple(item.pages), tuple(item.ends),
                item.pager.content_signatures(item.pages)), depth + 1)
        elif kind is dict:
            field(str(len(item)).encode("ascii"))
            for key, child in item.items():
                if type(key) is not str: raise ValueError("accepted target field names must be textual")
                visit(key, depth + 1); visit(child, depth + 1)
        elif kind in (tuple, list):
            field(str(len(item)).encode("ascii"))
            for child in item: visit(child, depth + 1)
        elif kind is str:
            field(str(len(item)).encode("ascii"))
            for start in range(0, len(item), 4096): field(item[start:start + 4096].encode("utf-8"))
        elif item is None or kind in (bool, int): field(str(item).encode("ascii"))
        elif kind is float and math.isfinite(item): field(item.hex().encode("ascii"))
        else: raise ValueError("accepted target source is outside its closed portable protocol")
    visit(value)
    return digest.hexdigest()


class UltraDeviceWorkingRestore:
    """Typed staging lifetime; the caller binds/adopts only the returned record.

    Requires a still-live StagedWorkingState and a prepared actual same-domain
    MPS adapter. It neither publishes an accepted owner nor changes the CPU
    decoded source. close/retry_cleanup retain failed lease acknowledgements.
    """
    def __init__(self, root, staged, *, resources, cancelled=None):
        if type(staged) is not StagedWorkingState or staged.record is None or staged._lease is None:
            raise TypeError("accepted device placement needs its actual admitted CPU decode owner")
        self.root, self.staged, self.resources, self.cancelled = root, staged, resources, cancelled
        self.record, self._lease, self._capsule = None, None, None
        self._values, self._pages, self._retired = {}, [], []
        self._target_fence, self._target_pins = None, None
        self._phase, self._closed = None, False
        self.allocator = None
        self.device = None

    def _cancel(self):
        if self.cancelled is not None and self.cancelled():
            raise UltraTemporalPause("accepted MPS target placement was cancelled before publication")

    def __enter__(self):
        if self._phase is not None or self._closed or self.record is not None or self._retired:
            raise RuntimeError("accepted device placement is active, closed or awaiting cleanup")
        self._phase = "prepare"
        try:
            with native_module_activity_scope(self.root), self.staged.borrow_record() as source:
                activity = current_device_activity()
                if activity is None: raise UltraTemporalPause("accepted MPS restore requires its actual prepared native device adapter")
                self.allocator = activity.allocator
                from .ultra_native_cortical_runtime import _regions
                devices = {region.control_owner._autograd_trigger.device for region in _regions(self.root)}
                if len(devices) != 1:
                    raise UltraTemporalPause("accepted target has no single actually placed native cortical authority")
                self.device = next(iter(devices))
                self.allocator.native_target(self.device)
                # The CPU stage's existing decode window admits these first
                # bounded raw scans; freeze the source baseline before any
                # new quota, compatibility or cancellation callback.
                before = _source_signature(source)
                if self.resources.device_allocator() is not self.allocator:
                    raise ValueError("accepted target placement cannot borrow another resource owner")
                self._lease = self.resources.acquire(65536 + _metadata_size(source) * 4,
                    "Ultra authenticated accepted target placement metadata")
                from .ultra_working_continuation import FORMAT, VERSION, _pairs
                from .ultra_native_cortical_runtime import _identifier, _integer
                if (type(source) is not dict or set(source) != {"format", "version", "ownerId", "revision", "epoch", "recentSpans", "accepted"}
                        or source["format"] != FORMAT or type(source["version"]) is not int or source["version"] != VERSION
                        or type(source["recentSpans"]) not in (tuple, list)):
                    raise ValueError("accepted target placement has another closed working schema")
                _identifier(source["ownerId"]); _integer(source["revision"], "accepted target revision"); _integer(source["epoch"], "accepted target epoch")
                for span in source["recentSpans"]:
                    if type(span) not in (tuple, list) or len(span) != 2: raise ValueError("accepted target recent span is malformed")
                    key, pairs = span
                    if type(key) is not str or len(key.encode()) > 4096: raise ValueError("accepted target span identity is invalid")
                    _pairs(pairs)
                self._cancel()
                capsule = source.get("accepted") if type(source) is dict else None
                if capsule is not None:
                    if type(capsule) is not UltraGenerationActivityState or capsule.state is None:
                        raise ValueError("accepted target placement lost its exact portable capsule")
                    from .ultra_execution_compatibility import require_ultra_execution_compatibility
                    require_ultra_execution_compatibility(capsule.state["implementationSha256"], self.root, self.device)
                if _source_signature(self.staged.record) != before:
                    raise RuntimeError("accepted CPU source changed during target authentication")
                self.record = self._place(source)
                self._target_fence = self.allocator.read_fence(tuple(self._values.values()))
                self._target_pins = self._target_fence.__enter__()
                self._cancel()
                if _source_signature(self.staged.record) != before:
                    raise RuntimeError("accepted CPU source changed before target publication")
                return self
        except BaseException as operation:
            self._closed = True
            try:
                with self._cleanup_scope(): self._cleanup()
            except BaseException as cleanup:
                _preserve_placement_stop(operation, cleanup, self)
                cleanup.operation_error = operation
                raise cleanup from operation
            raise
        finally: self._phase = None

    def _place(self, value, depth=0):
        if depth > 96: raise ValueError("accepted target source exceeds its closed nesting protocol")
        kind = type(value)
        if kind is torch.Tensor:
            self._cancel()
            identity = id(value)
            if identity not in self._values:
                self._values[identity] = self.allocator.from_cpu(value.detach(), device=self.device,
                    purpose="Ultra authenticated accepted cortical activity")
            return self._values[identity]
        if kind is UltraGenerationActivityState:
            result = UltraGenerationActivityState(self._place(value.state, depth + 1))
            if self._capsule is not None: raise ValueError("accepted source repeats its unique activity capsule")
            self._capsule = result
            # The exact capsule now owns all independently forked histories.
            self._pages.clear()
            return result
        if kind is PagedTensorSequence:
            page = value.fork(); self._pages.append(page)
            return page
        if kind is dict: return {key: self._place(item, depth + 1) for key, item in value.items()}
        if kind in (tuple, list):
            items = [self._place(item, depth + 1) for item in value]
            return tuple(items) if kind is tuple else items
        return value

    def _cleanup(self):
        try:
            if self._capsule is not None:
                self._capsule.close(); self._capsule = None
            while self._pages:
                self._pages[-1].close(); self._pages.pop()
            self.record = None
            self._values.clear()
            if self._lease is not None: self._retired.append(self._lease); self._lease = None
            while self._retired:
                self._retired[0].release(); self._retired.pop(0)
            if self._target_fence is not None and self._target_pins is not None:
                self._target_fence.__exit__(None, None, None)
                self._target_fence, self._target_pins = None, None
            if self.allocator is not None: self.allocator.retry_cleanup()
        except BaseException as error:
            error.retirement_owner = self
            raise

    def close(self):
        if self._phase is not None: raise RuntimeError("cannot reenter accepted target placement cleanup")
        self._phase, self._closed = "cleanup", True
        try:
            with self._cleanup_scope(): self._cleanup()
            self.staged = None
            self._closed = True
        finally: self._phase = None

    def _cleanup_scope(self):
        from .ultra_device_activity import UltraDeviceActivity
        current = current_device_activity()
        if current is not None and self.allocator is not None and current.allocator is not self.allocator:
            raise RuntimeError("accepted target cleanup cannot borrow another device owner")
        return (nullcontext(current) if current is not None or self.allocator is None
            else UltraDeviceActivity(self.allocator))

    retry_cleanup = close

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except BaseException as cleanup:
            _preserve_placement_stop(error, cleanup, self)
            raise
        return False


__all__ = ["UltraDeviceWorkingRestore"]
