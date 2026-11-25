"""Turn-local Main-authenticated quiet completion, separate from Stop/Steer.

Only the worker's live control receiver binds this scope. Tool output, model
prose and saved input cannot request it. The publication fence shares the
receiver lock so its acknowledgement is after the last accepted token/action.
No timer, retained writer, decoder token or replacement response is created.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import re


_CONTROL = ContextVar("omni_chat_self_wait", default=None)


@contextmanager
def bind_chat_self_wait(session, lock, *, cancelled=None):
    control = None if session is None else (session, lock, cancelled)
    token = _CONTROL.set(control)
    try:
        yield
    finally:
        _CONTROL.reset(token)


def self_wait_requested():
    control = _CONTROL.get()
    return (control is not None and control[0].self_wait_requested.is_set()
        and _explicit_control(control) is None)


def _explicit_control(control):
    session, _lock, cancelled = control
    if callable(cancelled) and cancelled(): return "cancelled"
    if session.requested.is_set(): return "steered"
    if session.suspension_requested.is_set() or session.suspension_freezing: return "suspended"
    return None


def self_wait_superseding_control():
    control = _CONTROL.get()
    return _explicit_control(control) if control is not None and control[0].self_wait_requested.is_set() else None


def current_self_wait_id():
    control = _CONTROL.get()
    if control is None:
        return None
    session, lock, _cancelled = control
    with lock:
        return session.self_wait_id if session.self_wait_requested.is_set() else None


def _finish_decision():
    control = _CONTROL.get()
    if control is None: return None
    session, lock, _cancelled = control
    with lock:
        session.generation_open = False
        if not session.self_wait_requested.is_set(): return None
        return session.self_wait_id, frozenset(session.published_action_ids), _explicit_control(control)


def finish_chat_self_wait(*, include_explicit=False):
    """Close only the live generation gate, retaining an authenticated receipt.

    The common finisher calls this before capturing its completed frontier, so
    a late reader request cannot ACK after the saved completion was decided.
    """
    decision = _finish_decision()
    if include_explicit:
        return decision
    return decision[:2] if decision is not None and decision[2] is None else None


def finalize_self_wait_chat(brain, context, *, stream_callback=None, cancel_check=None,
                            suspend_callback=None, published_tokens=0):
    """Resolve later explicit controls before entering an admitted finisher.

    A suspension that wins after quiet decoding ended saves that same finished
    frontier with the existing Source cursor. No assistant receipt is committed
    while paused, and no fresh generator/cache/input is manufactured.
    """
    decision = _finish_decision()
    if decision is not None:
        wait_id, published_actions, control = decision
        if control == "cancelled":
            from .brain import ChatGenerationCancelled
            raise ChatGenerationCancelled("chat generation was cancelled")
        if control == "steered":
            brain.decoder.last_generation_stop_reason = "steered"
            brain.decoder.last_generation_self_wait_id = None
        elif control == "suspended":
            if suspend_callback is None:
                raise RuntimeError("superseding suspension has no original completed-frontier owner")
            # This is private continuation metadata, not a committed quiet
            # message/proof. Resume finishes the exact accepted prior intent.
            brain.decoder.last_generation_stop_reason = "self-wait"
            brain.decoder.last_generation_self_wait_id = wait_id
            context["proposed_actions"] = [action for action in context["proposed_actions"]
                if action.get("actionId") in published_actions]
            from .chat_finalization import capture_chat_finalization_cursor
            inherited = (brain.__dict__.get("_ultra_inherited_execution_session")
                or brain.__dict__.get("_connected_execution_session"))
            cursor = capture_chat_finalization_cursor(brain, context, published_tokens=published_tokens,
                inherited_session=inherited)
            try:
                result = suspend_callback(context, cursor, cursor.continuation())
            except BaseException:
                # Retain the actual pending Source/cursor for the worker's
                # existing retryable output-custody error protocol.
                raise
            else:
                cursor.close()
                return result
            finally:
                brain.decoder.train(context["decoder_training_before_generation"])
    return brain._finish_chat_continuation(context, stream_callback=stream_callback, cancel_check=cancel_check,
        _chat_finalization_published_tokens=published_tokens)


def validate_self_wait_turn(assistant, trace, receipt):
    values = (assistant.get("self_wait_id"), trace.get("self_wait_id"), receipt.get("selfWaitId"))
    if all(value is None for value in values) and trace.get("generation_decoder_stop_reason") != "self-wait":
        return False
    if (not isinstance(values[0], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", values[0])
            or any(value != values[0] for value in values)
            or trace.get("generation_decoder_stop_reason") != "self-wait"
            or receipt.get("generationEnd", "complete") not in {"complete", "no-reply"}):
        raise ValueError("quiet self-wait has no exact saved Main control receipt")
    return True


@contextmanager
def self_wait_publication():
    """A short publication boundary; never hold it over native inference."""
    control = _CONTROL.get()
    if control is None:
        yield True
        return
    session, lock, _cancelled = control
    with lock:
        yield not session.self_wait_requested.is_set()
