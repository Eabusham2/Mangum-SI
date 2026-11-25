"""Retry only the actual failed Basic operation retained by the Worker.

This issues no model, beforeimage, compute permission or new Root. Normal
uncommitted work is not a failed operation. The existing original actors decide
their saved-Root fate and own every rollback/acceptance/retirement effect.
"""
from __future__ import annotations

import threading
import weakref

from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError


_FAILURES = weakref.WeakKeyDictionary()
_CUSTODY = set()


class _FailedOperation:
    def __init__(self, brain, domain, sessions, operations, parent):
        self.brain, self.domain = brain, domain
        self.sessions, self.operations, self.parent = sessions, operations, parent
        self.thread, self.busy = threading.get_ident(), False


def retain_basic_failed_operation(brain):
    """Called by the existing Worker failure branch before any unload/reload."""
    from .basic_native_factory import basic_brain_cleanup_domain
    from .basic_learning import _SESSIONS, _OPERATIONS
    from .basic_outer_fate import _BY_BRAIN
    domain = basic_brain_cleanup_domain(brain)
    if domain is None:
        return False
    existing = _FAILURES.get(brain)
    if existing is not None:
        if existing.domain is not domain or existing.thread != threading.get_ident():
            raise BasicSourceIntegrityError("Basic failure custody changed its actual host/domain/thread")
        return True
    sessions = tuple(value for value, origin in tuple(_SESSIONS.items()) if origin[0] is brain)
    operations = tuple(value for value, origin in tuple(_OPERATIONS.items()) if origin[0] is brain)
    parent = _BY_BRAIN.get(brain)
    if len(sessions) > 1 or len(operations) > 1:
        raise BasicSourceIntegrityError("Basic failure has multiple unresolved original operation owners")
    if not sessions and not operations and parent is None:
        # The callee already completed actual OLD/selected cleanup. Do not
        # invent a failure actor or later undo unrelated valid work.
        return True
    value = _FailedOperation(brain, domain, sessions, operations, parent)
    _FAILURES[brain] = value
    _CUSTODY.add(value)
    return True


def retry_basic_failed_operation(brain):
    """Explicit Load/Reload/Unload retries the SAME failed owners, never work."""
    from .brain import AdaptiveBrain
    if type(brain) is not AdaptiveBrain:
        return False  # Not an actual recorded Basic failure; no grant is issued.
    value = _FAILURES.get(brain)
    if value is None:
        return False
    from .basic_native_factory import basic_brain_cleanup_domain
    from .basic_learning import (_BRAIN_OPERATION, _SESSION, _SESSIONS, _OPERATIONS,
        _SESSION_RETIRED, _OPERATION_RETIRED)
    from .basic_outer_fate import _BY_BRAIN, require_basic_outer_retired
    from .chat_finalization import require_no_pending_finalization
    if (value.brain is not brain or value.domain is not basic_brain_cleanup_domain(brain)
            or value.thread != threading.get_ident() or value.busy):
        raise BasicSourceIntegrityError("Basic cleanup retry lost its original failed host/domain")
    if _BRAIN_OPERATION.get() is not None or _SESSION.get() is not None:
        raise BasicOwnerCleanupPending(value, RuntimeError("Basic failed cleanup cannot replace an active operation"))
    # A retained reply has its own original result/publication/transport owner.
    # This generic retry cannot steal it or rerun its neural finisher.
    require_no_pending_finalization(brain)
    current_parent = _BY_BRAIN.get(brain)
    if current_parent is not None and current_parent is not value.parent:
        raise BasicSourceIntegrityError("Basic failed cleanup cannot adopt a later Root")
    value.busy = True
    try:
        for session in value.sessions:
            origin = _SESSIONS.get(session)
            if origin is None:
                if session not in _SESSION_RETIRED:
                    raise BasicSourceIntegrityError("Basic failed session lost its actual retirement receipt")
            else:
                if origin[0] is not brain or origin[1] is not value.domain or origin[2] != value.thread:
                    raise BasicSourceIntegrityError("Basic failure retry selected another original session")
                session.retry_cleanup()
        for operation in value.operations:
            origin = _OPERATIONS.get(operation)
            if origin is None:
                if operation not in _OPERATION_RETIRED:
                    raise BasicSourceIntegrityError("Basic failed operation lost its actual retirement receipt")
            else:
                if origin[0] is not brain or origin[1] is not value.domain or origin[3] != value.thread:
                    raise BasicSourceIntegrityError("Basic failure retry selected another original operation")
                operation.retry_cleanup()
        parent = value.parent
        if parent is not None:
            if _BY_BRAIN.get(brain) is parent:
                fate = parent.reconcile_publication()
                snapshot = parent.snapshot
                if snapshot is not None and not snapshot._closed:
                    if fate is not None:
                        snapshot.accept(fate)
                    else:
                        snapshot.restore()
                    step = snapshot._step
                    if step is not None and not step._closed:
                        step.close()
                    if not snapshot._closed:
                        snapshot.close()
                parent.close()
            require_basic_outer_retired(parent, brain, value.domain)
        if (value.domain._batch_snapshot is not None or value.domain._learning_step is not None
                or _BY_BRAIN.get(brain) is not None):
            raise BasicOwnerCleanupPending(value, RuntimeError("Basic original failure still owns unfinished cleanup"))
        # Actual actor receipts, not a saved Boolean, established retirement.
        # This is cleanup success only, not new learning or a compute grant.
        _FAILURES.pop(brain)
        _CUSTODY.discard(value)
        value.sessions = value.operations = ()
        value.parent = value.brain = value.domain = None
        return True
    except BaseException as error:
        if getattr(error, "retirement_owner", None) is None:
            error.retirement_owner = value
        raise
    finally:
        value.busy = False
