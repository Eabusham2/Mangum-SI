"""One accepted working stream retaining exact private-parent cortical time.

This is a real activity composition, not an owner/cursor rename. Historical
readouts and schedules are independently pinned/copied under actual execution
and source-owner fences. Original private parent working owners remain alive
for inherited suspended executions; their sources are never mutated here.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib

from .connected_runtime import _address
from .ultra_connected_native import UltraNativeConnectedForest
from .ultra_native_cortical_runtime import UltraGenerationActivity, _Session, _region_address, execution_read
from .ultra_working_continuation import UltraWorkingContinuation


def compose_working_continuation(forest, parents, *, owner_id):
    """Copy accepted streams from the exact privately restored parent shells.

    ``parents`` is an ordered tuple of ``(component_region_id, working_owner)``;
    order is the already-reviewed retained-context order, not disk/history
    search. All retained source IDs and original cursor invocation IDs survive.
    No prompt is run, no token inferred, no source observation is admitted.
    """
    if type(forest) is not UltraNativeConnectedForest or forest._closed or forest.domain is None:
        raise TypeError("working composition needs its exact open connected native forest")
    parents = tuple(parents)
    expected = {parent.component.region_id: parent for parent in forest.parents}
    if (len(parents) != len(expected) or any(type(item) is not tuple or len(item) != 2 for item in parents) or
            len({key for key, _owner in parents}) != len(parents) or {key for key, _owner in parents} != set(expected)):
        raise ValueError("connected working composition must cover every deduplicated exact parent")
    for key, owner in parents:
        if (type(owner) is not UltraWorkingContinuation or owner._closed or
                owner.root() is not expected[key].component.root.decoder):
            raise ValueError("connected working source belongs to another private parent decoder")
    result = UltraWorkingContinuation(forest.decoder, owner_id=owner_id, resources=forest.domain.resources)
    activity, lease = None, None
    try:
        with execution_read(forest.decoder, kind="connected-working-composition"), ExitStack() as fences:
            for _key, owner in sorted(parents, key=lambda item: id(item[1])):
                fences.enter_context(owner._transition("connected-working-source-capture"))
                owner._cleanup(committed=True)
            before = tuple((key, owner._signature()) for key, owner in parents)
            # Reserve the complete replacement metadata BEFORE creating lists,
            # qualified span IDs, cursors, history indices or source ledgers.
            size = 32768 + sum(owner._metadata_bytes() * 3 + (0 if owner.activity is None else
                owner.activity._metadata_bytes() * 3) for _key, owner in parents)
            lease = result.resources.acquire(size, "Ultra connected exact retained source composition")
            spans = tuple((_address(key, span), references) for key, owner in parents
                for span, references in owner.recent_spans)
            named = tuple(key for key, _references in spans if key)
            if len(set(named)) != len(named):
                raise ValueError("connected retained spans repeat an original qualified source address")
            activity = UltraGenerationActivity(forest.decoder,
                invocation_id="connected-working:" + hashlib.sha256(owner_id.encode()).hexdigest())
            for _key, owner in parents:
                source = owner.activity
                if source is None: continue
                if (type(source) is not UltraGenerationActivity or source.branch_id is not None or
                        source.root() is not owner.root()):
                    raise ValueError("only accepted original parent activity may join the composite stream")
                with source._transition("fork"):
                    for session in source.sessions.values():
                        region = session.cursor.region
                        address = _region_address(forest.decoder, region)
                        if address in activity.sessions or activity.regions.get(address) is not region:
                            raise ValueError("connected working parents share or omit a qualified cortical lifetime")
                        cursor = session.cursor.fork()
                        copied = _Session(cursor, 0, session.exact_ids, session.observation_ids,
                            session.internal_cycle, cycle_origin=session.internal_cycle)
                        # Attach before history admission so failure cleanup
                        # retains the already-owned cursor exactly once.
                        activity.sessions[address] = copied
                        copied.history = session.history.fork(forest.decoder)
            if tuple((key, owner._signature()) for key, owner in parents) != before:
                raise RuntimeError("a parent accepted stream changed during connected composition admission")
            activity.source_prefix, activity.source_namespace, activity.pending = (), None, None
            with result._transition("connected-working-publication"):
                result.activity, activity = activity, None
                result.recent_spans, result._lease, old = spans, lease, result._lease
                lease = None
                result._retire(old)
                result._cleanup(committed=True)
        return result
    except BaseException as operation:
        failure = None
        if activity is not None:
            try: activity.close()
            except BaseException as error:
                result._retire(activity); failure = error
        if lease is not None: result._retire(lease)
        try: result.close()
        except BaseException as error: failure = failure or error
        if failure is not None:
            failure.retirement_owner = result
            raise failure from operation
        raise


__all__ = ["compose_working_continuation"]
