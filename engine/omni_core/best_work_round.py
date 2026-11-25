"""Owner-only branch advances around joined, pure decoder waves.

No sampler, action head, Ponder callback or world inbox runs on a worker.
Completed events are retained across a partial-round suspension.
"""
from __future__ import annotations


def advance_staged_round(active, completed, *, dispatch, suspended, interrupted, suspension_type):
    events = dict(completed)
    ready = []
    paused = False

    def advance(specification, session):
        nonlocal paused
        try:
            event = session.advance()
        except suspension_type:
            paused = True
            return
        except InterruptedError:
            # An actual native Stop is not a failed proposal to discard and
            # continue past. The scheduler retains its exact cleanup owner.
            raise
        except Exception as error:
            events[str(specification.index)] = {"error": type(error).__name__, "message": str(error)}
            return
        if event is not None and "forwardRequest" in event:
            ready.append((specification, session, event["forwardRequest"]))
        else:
            events[str(specification.index)] = event

    for specification, session, _metadata in active:
        if str(specification.index) in events:
            continue
        if interrupted() or suspended():
            paused = not interrupted()
            break
        advance(specification, session)
    if paused or suspended():
        return {"events": events, "suspended": True}
    if interrupted():
        return {"events": events}
    execution = {}
    if ready:
        dispatch_failure = None
        try:
            execution = dispatch(tuple(request for _spec, _session, request in ready))
        except BaseException as error:
            dispatch_failure = error
        if execution.get("suspended") is True:
            if any(request.running or request.done for _spec, _session, request in ready):
                raise RuntimeError("deferred wave already executed an owned forward")
            return {"events": events, "execution": execution, "suspended": True}
        # No worker survives dispatch. Every computed result must be consumed
        # on its owner before an exact freeze, including sampled private Ponder.
        for _specification, _session, request in ready:
            if request.running:
                raise RuntimeError("Best Work dispatch returned an unjoined forward")
            if not request.done:
                if dispatch_failure is not None:
                    raise dispatch_failure
                raise RuntimeError("Best Work dispatch omitted a ready forward")
        if dispatch_failure is not None:
            # Source/RNG/qualification or submitted-forward failures are
            # terminal for this wave. Do not feed unverified results into
            # owner action heads, even when other tasks happened to finish.
            raise dispatch_failure
        for specification, session, request in ready:
            advance(specification, session)
    return {"events": events, "execution": execution, "suspended": paused or bool(suspended())}
