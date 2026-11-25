"""Structural COW snapshot of one cache, no model/Torch/I/O on import.

The native caller validates closed cache types and supplies activity sharing,
small tensor copies and constructors. Never deepcopy a decoder or replay text.
"""


class ActivitySiblingRetirement:
    """Retry only independent activities whose close did not acknowledge."""

    def __init__(self, values):
        self._pending = [value for value in values if value is not None]
        self._settling = False

    def close(self):
        if self._settling:
            raise RuntimeError("activity retirement cannot reenter its active owner")
        self._settling = True
        try:
            first = None
            index = 0
            while index < len(self._pending):
                try:
                    self._pending[index].close()
                except BaseException as failure:
                    if first is None:
                        first = failure
                    index += 1
                else:
                    self._pending.pop(index)
            if first is not None:
                try:
                    first.activity_retirement_owner = self
                    if getattr(first, "retirement_owner", None) is None:
                        first.retirement_owner = self
                except BaseException:
                    pass
                raise first
        finally:
            self._settling = False


def retire_activity_siblings(values, *, operation_error=None, deferred_owner=None):
    """Preserve the operation error without dropping any refused sibling.

    A caller may identify an exact inner owner whose close already refused.
    That owner is retained for the caller's retry, not immediately retried.
    """
    owner = prior_owner = prior_activity = None
    if operation_error is not None:
        try:
            prior_owner = getattr(operation_error, "retirement_owner", None)
            prior_activity = getattr(operation_error, "activity_retirement_owner", None)
        except BaseException:
            pass
    try:
        owner = ActivitySiblingRetirement(values)
        owner.close()
    except BaseException as cleanup:
        if operation_error is None:
            raise
        try:
            operation_error.activity_retirement_error = cleanup
            if owner is not None:
                if type(prior_activity) is ActivitySiblingRetirement:
                    owner._pending.insert(0, prior_activity)
                if deferred_owner is not None and deferred_owner is not prior_activity:
                    owner._pending.insert(0, deferred_owner)
                operation_error.activity_retirement_owner = owner
                if prior_owner is None or prior_owner is prior_activity or prior_owner is deferred_owner:
                    operation_error.retirement_owner = owner
            if getattr(operation_error, "cleanup_error", None) is None:
                operation_error.cleanup_error = cleanup
        except BaseException:
            pass


class CacheFork:
    def __init__(self, cache=None):
        self.cache, self.leases = cache, []
        self._unattached = []
        self.closed = self._settling = False

    def close(self):
        if self.closed: return
        if self._settling: raise RuntimeError("cache fork retirement cannot reenter its active owner")
        self._settling = True
        try:
            if self.cache is not None:
                # Once the exact decoder cache exists it alone owns these
                # children, including a Stop at the construction boundary.
                self._unattached.clear()
                self.cache.close()
                self.cache = None
            while self._unattached:
                self._unattached[-1].close()
                self._unattached.pop()
            while self.leases:
                # Retain each exact lease until its acknowledgement.
                self.leases[-1].release()
                self.leases.pop()
            self.closed = True
        finally:
            self._settling = False

    def take(self):
        if self.closed: return None
        if self._settling: raise RuntimeError("cache fork transfer cannot reenter its active owner")
        if self._unattached: raise RuntimeError("cannot take a cache fork with unpublished child owners")
        self._settling = True
        try:
            # Settle only the admission leases, not the cache's live pages.
            # A missing acknowledgement leaves the cache and remaining
            # leases here for the original owner's close/retry.
            while self.leases:
                self.leases[-1].release()
                self.leases.pop()
            value, self.cache = self.cache, None
            self.closed = True
            return value
        finally:
            self._settling = False

    def settle_delivery_admission(self):
        """Acknowledge the original leases without transferring the cache."""
        if self.closed or self._settling or self._unattached or self.cache is None:
            raise RuntimeError("cache fork must remain privately held during delivery retirement")
        self._settling = True
        try:
            while self.leases:
                self.leases[-1].release()
                self.leases.pop()
        finally:
            self._settling = False


def fork_decoder_cache(cache, *, activity, tensor, workspace, attention, decoder, reserve_metadata, pure_only=False):
    """Independent mutable containers; only immutable pages are shared.

    Every raw tensor callback returns (independent tensor, held reservation).
    On a partial failure all acquired page references/leases are released.
    """
    if type(pure_only) is not bool: raise ValueError("pure cache selection is a closed data-constructor choice")
    result = CacheFork()
    try:
        lease = reserve_metadata(1024 + 512 * (len(cache.workspace) + len(cache.attention)))
        if lease is not None: result.leases.append(lease)
        def clone(value):
            if value is None: return None
            shared = activity(value)
            if shared is not None:
                result._unattached.append(shared)
                return shared
            copied, lease = tensor(value)
            if lease is not None: result.leases.append(lease)
            return copied
        chunks = [workspace(clone(chunk.queries), clone(chunk.mass), clone(chunk.weighted_values)) for chunk in cache.workspace]
        layers = [attention(clone(layer.key), clone(layer.value)) for layer in cache.attention]
        if pure_only:
            # A DATA-only constructor receives no hidden sum, neural state or
            # trial placeholders. Ordinary callers keep their exact old path.
            result.cache = decoder(cache.length, cache.signature, chunks, layers, clone(cache.memory_hidden))
        else:
            result.cache = decoder(cache.length, cache.signature, chunks, layers,
                clone(cache.hidden_sum), clone(cache.memory_hidden), clone(cache.neural_state))
        result._unattached.clear()
        if result.leases and callable(getattr(result.leases[0], "mark_allocated", None)):
            result.leases[0].mark_allocated(1024 + 512 * (len(cache.workspace) + len(cache.attention)))
        return result
    except BaseException as error:
        try:
            result.close()
        except BaseException as cleanup:
            # A failed cleanup is secondary to the original refusal/Stop.
            # Preserve any nested callback's exact owner as well as ours.
            try:
                error.cache_fork_retirement_owner = result
                error.cache_fork_cleanup_error = cleanup
                if getattr(error, "retirement_owner", None) is None: error.retirement_owner = result
                if getattr(error, "cleanup_error", None) is None: error.cleanup_error = cleanup
            except BaseException:
                pass
        raise


if __package__:
    # The exact prefill guard walks the original cache-retirement branches
    # too. Record definitions at import, never from a later live invocation.
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
