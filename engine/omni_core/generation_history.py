"""Growing response-history admission, independent of attention-tile limits.

The quantum is an allocation granularity, never a response-length limit. Each
RAM promise stays with the exact native storages until their last views die,
including detached suspension cursors. No learned owner or cursor authority is
created here. Real accelerator operators retain their separate device owner.
"""
from __future__ import annotations

import threading
import weakref
from itertools import islice

import torch


OUTPUT_HISTORY_QUANTUM = 64
_RETIRED = set()
_RETIRE_LOCK = threading.RLock()
_REAP_LOCAL = threading.local()


class GenerationHistoryCustodyError(RuntimeError):
    def __init__(self, owner, error):
        self.retirement_owner, self.operation_error = owner, error
        super().__init__("response history retains its RAM promise for retryable cleanup")


class _HistoryPromise:
    def __init__(self, lease):
        self.lease, self.active, self.storages = lease, True, {}

    def bind(self, value):
        if not self.active:
            raise RuntimeError("response history promise is no longer accepting outputs")
        storage = value.untyped_storage()
        key = storage._cdata
        if key in self.storages:
            return
        weak = storage._weak_ref()
        self.storages[key] = weak
        weakref.finalize(storage, self._storage_released)

    def _storage_released(self):
        try:
            self.retry_cleanup()
        except BaseException:
            # Failed cleanup is still charged by the original real lease.
            # Keep the exact owner, not a swallowed unowned ledger token.
            with _RETIRE_LOCK:
                _RETIRED.add(self)

    def retry_cleanup(self):
        for key, weak in tuple(self.storages.items()):
            if torch.UntypedStorage._expired(weak):
                torch.UntypedStorage._free_weak_ref(weak)
                del self.storages[key]
        if self.active or self.lease is None:
            return
        if self.storages:
            # Python's wrapper finalizer can precede the last C++ storage
            # decrement. Keep the native weak proof and retry after that
            # decrement, rather than crediting live bytes or losing custody.
            with _RETIRE_LOCK:
                _RETIRED.add(self)
            return
        try:
            self.lease.release()
        except BaseException as error:
            with _RETIRE_LOCK:
                _RETIRED.add(self)
            raise GenerationHistoryCustodyError(self, error) from error
        self.lease = None
        with _RETIRE_LOCK:
            _RETIRED.discard(self)

    def close(self):
        self.active = False
        self.retry_cleanup()


class ExactWindowRetirement(_HistoryPromise):
    """The joined input's original grant, not a new storage/admission plan."""
    def __init__(self):
        super().__init__(None)
        self.handled_stop = None

    def retire(self, operation_error=None):
        if operation_error is None:
            operation_error = self.handled_stop
        self.handled_stop = None
        try:
            self.close()
        except GenerationHistoryCustodyError as custody:
            # _HistoryPromise already queued this *same* lease for the
            # existing retry pass. Preserve the outgoing primary exception.
            cleanup = custody.operation_error
            report = cleanup if operation_error is None else operation_error
            try:
                report.exact_window_retirement_owner = self
                if operation_error is not None:
                    report.exact_window_cleanup_error = cleanup
            except BaseException:
                pass  # The existing retry owner still holds the lease.
            if operation_error is None:
                raise cleanup from None


def retry_generation_history_cleanup():
    """Retry already-retired promises; never release a live native storage."""
    if getattr(_REAP_LOCAL, "active", False):
        return
    _REAP_LOCAL.active = True
    try:
        # A status tick is one bounded pass, never a drain/wait or GC cycle.
        with _RETIRE_LOCK:
            pending = tuple(islice(_RETIRED, 64))
        for owner in pending:
            owner.retry_cleanup()
    finally:
        _REAP_LOCAL.active = False


class GenerationHistoryAdmission:
    def __init__(self, pager):
        self.policy = getattr(pager, "resource_policy", None)
        self.capacity, self.current, self.closed, self._busy = 0, None, False, False

    def ensure_next(self, generated, output_count, token_limit):
        if self.closed or self._busy:
            raise RuntimeError("response history admission cannot close or reenter during allocation")
        if type(output_count) is not int or output_count < 0 or (
                token_limit is not None and (type(token_limit) is not int or token_limit < 1 or output_count >= token_limit)):
            raise ValueError("response history needs its exact next output frontier")
        if output_count < self.capacity:
            return
        capacity = ((output_count // OUTPUT_HISTORY_QUANTUM) + 1) * OUTPUT_HISTORY_QUANTUM
        if token_limit is not None:
            capacity = min(capacity, token_limit)
        self._busy = True
        pending, operation = None, None
        try:
            retry_generation_history_cleanup()
            reserve = getattr(self.policy, "reserve_ram", None)
            if callable(reserve):
                prefix = int(generated.shape[1]) - output_count
                tensor_bytes = (prefix + capacity) * int(generated.shape[0]) * generated.element_size()
                # Current/next/native publication views and bounded Python
                # entropy/log-probability/frontier metadata share this promise.
                charge = 3 * tensor_bytes + 256 * int(generated.shape[0]) * capacity + 65536
                # The original device check can Stop after the RAM grant.
                # Prepare its retry owner before the grant can exist.
                pending = _HistoryPromise(None)
                pending.lease = reserve(charge, "growing response token history")
                if generated.device.type != "cpu":
                    self.policy.require_device(generated.device, 2 * tensor_bytes,
                        "growing response token history device allocation")
            previous = self.current
            self.current, self.capacity = pending, capacity
            pending = None
            if previous is not None:
                previous.close()
        except BaseException as error:
            operation = error
            raise
        finally:
            self._busy = False
            if pending is not None and pending.lease is not None:
                try:
                    pending.close()
                except GenerationHistoryCustodyError as cleanup:
                    if not isinstance(operation, InterruptedError):
                        raise
                    # The same lease remains on the existing cleanup queue.
                    # A refused acknowledgement must not replace the Stop.
                    try:
                        operation.generation_history_retirement_owner = pending
                        operation.generation_history_cleanup_error = cleanup.operation_error
                    except BaseException:
                        pass

    def bind(self, generated):
        if self.closed:
            raise RuntimeError("response history owner is closed")
        if self.current is not None:
            self.current.bind(generated)

    def close(self):
        if self.closed:
            return
        if self._busy:
            raise RuntimeError("response history cannot close inside an allocation callback")
        if self.current is not None:
            self.current.close()
        self.closed = True


__all__ = ["GenerationHistoryAdmission", "GenerationHistoryCustodyError",
    "OUTPUT_HISTORY_QUANTUM", "retry_generation_history_cleanup"]


if __package__:
    # Metal calibration uses the same RAM-promise machinery. Its exact
    # prefix proof must bind these original definitions before any trial.
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
