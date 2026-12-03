"""Successful observed neural activity in its real Basic operation phase.

Working-only capture is operational activity, not a reason to copy/save a
whole model. A real neural observation shares the existing source beforeimage
and remains distinguishable from unobserved/private generation. Only the
ordinary saved-Root boundary can acknowledge that phase.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import functools
import threading
import weakref

import torch

from .basic_packed_owner import BasicSourceIntegrityError


_KEY = object()
_CURRENT = ContextVar("omni_actual_basic_observed_sensory_phase", default=None)
_MARKERS, _SUCCEEDED = weakref.WeakSet(), weakref.WeakSet()
_BY_OPERATION, _ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()


class _ObservedPhase:
    def __init__(self, key, brain, operation):
        if key is not _KEY: raise TypeError("Basic sensory markers have no public/JSON issuer")
        operation.require()
        self.brain, self.domain, self.step, self.snapshot = brain, operation.domain, operation.step, operation.snapshot
        self.operation, self.source_token = weakref.ref(operation), operation.snapshot.source_token
        self.thread, self.observations, self.source_id = threading.get_ident(), 0, ""
        self.before_checksum = brain.parameter_checksum()
        _MARKERS.add(self); _BY_OPERATION[operation] = self
        _ORIGINS[self] = brain, operation.domain, operation.step, operation.snapshot, self.source_token, self.thread, self.before_checksum

    def require(self):
        from .basic_learning import _current_brain_operation, require_basic_learning_step
        original = _ORIGINS.get(self)
        operation = self.operation()
        if (self not in _MARKERS or original is None or operation is None or _BY_OPERATION.get(operation) is not self
                or self.brain is not original[0] or self.domain is not original[1] or self.step is not original[2]
                or self.snapshot is not original[3] or self.source_token is not original[4] or self.thread != original[5]
                or self.before_checksum != original[6] or threading.get_ident() != original[5]
                or _current_brain_operation(self.brain, self.domain) is not operation
                or operation.snapshot is not self.snapshot or operation.step is not self.step
                or self.snapshot.source_token is not self.source_token or self.snapshot._fate is not None
                or operation.sealed or operation.closing):
            raise BasicSourceIntegrityError("Basic sensory marker lost its exact original operation/source phase")
        require_basic_learning_step(self.step)
        if self.step._failed or self.step._admitting or self.step._closing or self.step.phase != "collecting":
            raise RuntimeError("Basic observed activity has an unresolved actual causal phase")
        return self

    def observed(self, source_id):
        self.require()
        if (_CURRENT.get() is not self or type(source_id) is not str or not source_id
                or len(source_id) > 4096 or "\0" in source_id):
            raise TypeError("Basic observation must return successfully in its original source scope")
        if not self.observations: self.source_id = source_id
        self.observations += 1
        _SUCCEEDED.add(self)


@contextmanager
def basic_observed_sensory_phase(brain):
    """Early real neural phase; a successful marker is not itself a commit."""
    from .basic_learning import basic_domain_for_brain, basic_operation_scope, _current_brain_operation
    domain = basic_domain_for_brain(brain)
    if domain is None:
        yield None
        return
    with basic_operation_scope(brain), torch.no_grad():
        operation = _current_brain_operation(brain, domain)
        if operation is None: raise RuntimeError("Basic sensory observation has no actual early operation")
        marker = _BY_OPERATION.get(operation)
        if marker is None: marker = _ObservedPhase(_KEY, brain, operation)
        marker.require()
        previous = _CURRENT.get()
        if previous not in (None, marker): raise RuntimeError("Basic observation cannot borrow another actual source phase")
        token = _CURRENT.set(marker)
        try: yield marker
        finally: _CURRENT.reset(token)


def commit_basic_observed_phase(brain):
    """Known actual saved-Root fate or None; never an assistant/turn receipt."""
    from .basic_learning import basic_domain_for_brain, _current_brain_operation
    from .basic_outer_fate import require_basic_outer_retired
    domain = basic_domain_for_brain(brain)
    if domain is None: return None
    operation = _current_brain_operation(brain, domain)
    if operation is None: return None
    marker = _BY_OPERATION.get(operation)
    if marker is None or marker not in _SUCCEEDED: return None
    marker.require()
    parent = marker.snapshot.outer_owner
    if parent is None:
        raise RuntimeError("private sensory trial cannot publish an actual observed Root")
    brain._save_observed_neural_boundary(marker.before_checksum, marker.source_id)
    require_basic_outer_retired(parent, brain, domain)
    fate = parent._fate
    from .basic_outer_fate import BasicOuterFate, _FATES
    if (type(fate) is not BasicOuterFate or fate not in _FATES or fate.owner is not parent
            or fate.snapshot is not marker.snapshot or marker.snapshot._fate != "accepted"):
        raise BasicSourceIntegrityError("observed sensory save returned without its actual original Root fate")
    return fate


def basic_neural_live_lifetime(method):
    """Only neural packet retention enters a learned-state operation.

    A chat's actual multisave session keeps the phase until its normal or
    zero-token/Stop boundary. A standalone neural packet saves before return.
    Working-only packets do neither; their operational route owns the activity.
    """
    @functools.wraps(method)
    def invoke(brain, current, *args, **kwargs):
        from .basic_learning import basic_domain_for_brain, _SESSION
        if basic_domain_for_brain(brain) is None:
            if getattr(brain, "_mini_native_host", None) is not None:
                from .mini_live_packet_learning import integrate_mini_live_packet
                return integrate_mini_live_packet(method, brain, current, *args, **kwargs)
            return method(brain, current, *args, **kwargs)
        if kwargs.get("retention", "neural") == "working":
            with torch.no_grad(): return method(brain, current, *args, **kwargs)
        standalone = _SESSION.get() is None
        with basic_observed_sensory_phase(brain) as marker:
            result = method(brain, current, *args, **kwargs)
            observation = result[0]
            marker.observed("live-neural:" + observation["packetSha256"])
            if standalone: commit_basic_observed_phase(brain)
            return result
    return invoke


def basic_sensory_generation_read(brain):
    """Conditioning is a read; actual neural live packets own their own phase."""
    from .basic_learning import basic_domain_for_brain
    return nullcontext() if basic_domain_for_brain(brain) is None else torch.no_grad()


@contextmanager
def basic_chat_read_scope(brain):
    """One Basic read frontier for both execution and verified cache restore."""
    from .basic_query_memory import scope as query_memory_scope
    from .basic_ttt_memory import chat_scope
    from .basic_shared_ttt import chat_scope as shared_memory_scope
    from .basic_request_adaptation import chat_scope as request_adaptation_scope
    with chat_scope(brain), shared_memory_scope(brain), request_adaptation_scope(brain), (
            query_memory_scope(brain) if brain.config.online_learning else nullcontext()):
        yield


def basic_chat_lifetime(method):
    """One real chat session, with distinct actual saved observation phases.

    A Stop/zero-token yield must not silently undo successfully observed
    neural input. Private candidates and unsuccessful observations never
    receive an observed-phase commit from this boundary.
    """
    @functools.wraps(method)
    def invoke(brain, *args, **kwargs):
        from .basic_learning import basic_domain_for_brain, basic_operation_session
        if basic_domain_for_brain(brain) is None:
            return method(brain, *args, **kwargs)
        from .brain import ChatGenerationCancelled
        with basic_operation_session(brain), basic_chat_read_scope(brain):
            try:
                result = method(brain, *args, **kwargs)
            except (ChatGenerationCancelled, InterruptedError):
                commit_basic_observed_phase(brain)
                raise
            if isinstance(result, dict) and result.get("zeroTokenYield") is True:
                commit_basic_observed_phase(brain)
            return result
    return invoke


__all__ = ["basic_observed_sensory_phase", "commit_basic_observed_phase", "basic_neural_live_lifetime",
    "basic_sensory_generation_read", "basic_chat_read_scope", "basic_chat_lifetime"]
