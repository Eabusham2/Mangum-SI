"""Lexical selection of unloaded Mini owner allocations, never load admission."""
from contextlib import contextmanager
from contextvars import ContextVar
import threading


_SOURCE = ContextVar("omni_mini_unpublished_forest_checkpoint", default=None)


def mini_checkpoint_active(pager):
    frame = _SOURCE.get()
    if frame is None:
        return False
    if not frame[2] or frame[0] is not pager or frame[1] != threading.get_ident():
        raise RuntimeError("Mini checkpoint cannot borrow another or retired construction scope")
    return True


@contextmanager
def _mini_checkpoint_scope(pager):
    if _SOURCE.get() is not None:
        raise RuntimeError("Mini checkpoint construction scopes cannot overlap")
    frame = [pager, threading.get_ident(), True]
    token = _SOURCE.set(frame)
    try:
        yield
    finally:
        frame[2] = False
        _SOURCE.reset(token)
