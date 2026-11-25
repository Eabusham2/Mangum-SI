"""Request-local Best Work retirement; never replay search or speech."""
from __future__ import annotations

from .best_work import BestWorkRetirement


class BestWorkCleanupPending(RuntimeError):
    """The original loaded brain still owns unsettled private search state."""
    def __init__(self):
        super().__init__("Best Work is waiting for its previous private branch cleanup")
        self.data = {"bestWorkCleanupPending": True, "recoverable": True}


def pending_best_work_retirements(brain):
    return bool(brain.__dict__.get("_best_work_retirements"))


def keep_best_work_retirement(brain, owner):
    if type(owner) is not BestWorkRetirement or not owner.pending:
        return
    pending = brain.__dict__.setdefault("_best_work_retirements", [])
    if not any(item is owner for item in pending):
        pending.append(owner)


def retry_best_work_retirements(brain):
    pending = brain.__dict__.get("_best_work_retirements")
    if not pending:
        return
    if brain.__dict__.get("_best_work_retirement_retry_active"):
        raise BestWorkCleanupPending()
    brain.__dict__["_best_work_retirement_retry_active"] = True
    failure = None
    try:
        for owner in tuple(pending):
            try:
                owner.retry_cleanup()
            except BaseException as error:
                if failure is None:
                    failure = error
            else:
                pending.remove(owner)
        if not pending:
            brain.__dict__.pop("_best_work_retirements", None)
    finally:
        brain.__dict__.pop("_best_work_retirement_retry_active", None)
    if failure is not None:
        if not isinstance(failure, Exception) or isinstance(failure, InterruptedError):
            raise failure
        raise BestWorkCleanupPending() from failure


def close_best_work_boundary(brain, owner, operation_error=None, *, preserve_return=False):
    """Settle this holder once without replacing an active operation error."""
    try:
        owner.retry_cleanup()
    except BaseException as cleanup:
        keep_best_work_retirement(brain, owner)
        error = cleanup if operation_error is None else operation_error
        try:
            if getattr(error, "best_work_retirement_owner", None) is None:
                error.best_work_retirement_owner = owner
            if operation_error is not None and getattr(error, "best_work_cleanup_error", None) is None:
                error.best_work_cleanup_error = cleanup
        except BaseException:
            pass
        if operation_error is None and not preserve_return:
            raise
