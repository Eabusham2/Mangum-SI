"""Borrow an existing exact fitted Standard leaf; never start a search."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import weakref


_ACTIVE = ContextVar("omni_private_fitted_standard_projection", default=None)


@dataclass(frozen=True)
class FittedGpuLeaf:
    placement: weakref.ReferenceType
    key: tuple
    fingerprint: tuple

    def current(self):
        adapter = self.placement()
        return adapter is not None and adapter.fitted_gpu_current(self.key, self.fingerprint)


class FittedProjectionScope:
    def __init__(self, policy, stopped, *, expected=None):
        self.policy, self.stopped, self.expected = policy, stopped, expected
        self.completed, self.missed = [], False

    @contextmanager
    def activate(self):
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def can_run(self, leaf):
        if self.expected is not None:
            at = len(self.completed)
            if at >= len(self.expected) or leaf != self.expected[at]:
                self.missed = True
                return False
        return True

    def exact(self):
        return not self.missed and (self.expected is None or tuple(self.completed) == self.expected)


@dataclass(frozen=True)
class FittedDecodeCost:
    """Device footprints of both complete timed arms; no sample/output data."""
    ordinary: tuple
    staged: tuple

    def current(self):
        checked = []
        for leaf in (*self.ordinary, *self.staged):
            if leaf not in checked:
                if not leaf.current():
                    return False
                checked.append(leaf)
        return True

    def replay(self, stopped):
        placement = (self.ordinary or self.staged)[0].placement()
        return None if placement is None else FittedProjectionScope(placement.policy, stopped, expected=self.staged)


def replay_fitted_projection(function, activity, signs, states, width, rows, owner, *, transpose=False):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    scope = _ACTIVE.get()
    if type(scope) is not FittedProjectionScope or transpose or owner is None:
        return None
    from .operation_auto_registry import PRIVATE_OPERATION
    from .standard_measured_projection import _StandardSearch
    if not PRIVATE_OPERATION.get():
        return None
    pager = getattr(owner, "_native_core_pager", None) or getattr(owner, "_router_state_pager", None)
    policy = getattr(pager, "shared_resource_policy", None) or getattr(pager, "resource_policy", None)
    if policy is not scope.policy or policy is None:
        return None
    adapter = vars(policy).get("_standard_measured_projection")
    if type(adapter) is not _StandardSearch:
        return None
    return adapter.replay_fitted_gpu(scope, function, activity, signs, states, width, rows, owner, pager)
