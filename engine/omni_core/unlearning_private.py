"""Ephemeral Main-issued authority for one pending native weight operation.

Tokens never enter model prompts, job records, source policies or checkpoints.
Only Worker dispatch installs a scope; plain operation IDs grant no bypass.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import secrets
import weakref

from .unlearning_fence import read_source_fence, marker_for


_CURRENT = ContextVar("omni_actual_private_unlearning_request", default=None)
_METHODS = {"weight_program", "weight_inspect", "weight_clear_context", "weight_unlearning_sources",
    "weight_unlearning_count_tokens", "weight_unlearning_prepare_sources", "weight_unlearning_apply", "connected_mini_factor"}


class _Scope:
    def __init__(self, worker, brain, fence, fence_sha256):
        self.worker, self.brain = weakref.ref(worker), weakref.ref(brain)
        self.brain_id, self.engine = brain.brain_id, Path(brain.engine_path).resolve()
        self.operation_id, self.marker = fence["operationId"], marker_for(fence)
        self.fence_sha256 = fence_sha256
        self.method = None

    def require(self, *, exact_file=False):
        worker, brain = self.worker(), self.brain()
        if (worker is None or brain is None or worker.brains.get(self.brain_id) is not brain
                or Path(brain.engine_path).resolve() != self.engine):
            raise RuntimeError("private unlearning operation lost its exact loaded worker owner")
        fence = read_source_fence(self.brain_id, policy=brain.resource_policy,
            expected_file_sha256=self.fence_sha256 if exact_file else None)
        if (fence is None or fence["operationId"] != self.operation_id or marker_for(fence) != self.marker
                or fence["state"] not in ("selecting", "committing", "complete")):
            raise RuntimeError("private unlearning operation lost its exact current source policy")
        return fence


def begin_private_operation(worker, brain, operation_id, fence_sha256):
    from .unlearning_fence import _sha
    _sha(fence_sha256)
    fence = read_source_fence(brain.brain_id, policy=brain.resource_policy, expected_file_sha256=fence_sha256)
    if fence is None or fence["operationId"] != operation_id or fence["state"] not in ("selecting", "committing", "complete"):
        raise RuntimeError("private weight work needs its actual current installation operation")
    from .unlearning_replay import validate_replay_cutoff
    cutoff = fence["cutoffs"].get("nativeReplay")
    if cutoff is None and len(brain.replay): raise RuntimeError("private weight work needs its frozen exact old-replay cutoff")
    if cutoff is not None: validate_replay_cutoff(brain.replay, cutoff)
    registry = worker.__dict__.setdefault("_private_unlearning_scopes", {})
    for key, old in list(registry.items()):
        if old.brain_id == brain.brain_id: registry.pop(key, None)
    token = secrets.token_hex(32)
    registry[token] = _Scope(worker, brain, fence, fence_sha256)
    return {"format": "omni-private-unlearning-operation", "version": 1, "brainId": brain.brain_id,
        "operationId": operation_id, "token": token}


@contextmanager
def private_operation_request(worker, token, method, params):
    if token is None:
        yield
        return
    scope = worker.__dict__.get("_private_unlearning_scopes", {}).get(token)
    if scope is None or method not in _METHODS or params.get("brainId") != scope.brain_id:
        raise RuntimeError("this request has no actual Main-issued private unlearning operation")
    scope.require()
    if scope.method is not None: raise RuntimeError("private unlearning request cannot reenter its operation")
    scope.method = method
    active = _CURRENT.set(scope)
    try: yield
    finally: scope.method = None; _CURRENT.reset(active)


def permits_brain(brain, fence):
    scope = _CURRENT.get()
    if scope is None or scope.brain_id != brain.brain_id or scope.marker != marker_for(fence): return False
    scope.require()
    return brain is scope.brain() and scope.method in _METHODS


def require_private_source_cleanup(brain, marker):
    """Only the actual Worker-issued apply RPC may enter Root publication."""
    scope = _CURRENT.get()
    if (scope is None or scope.method != "weight_unlearning_apply" or scope.brain() is not brain
            or scope.marker != marker):
        raise RuntimeError("native source cleanup needs its original private apply authority")
    fence = scope.require(exact_file=True)
    if fence["state"] not in ("committing", "complete") or not fence["hostClean"] or fence["chatConsent"] == "pending":
        raise RuntimeError("native source cleanup needs the actual consented host source selection")
    return fence


def require_private_mini_weight_operation(brain, method):
    """Require the original issued token, not the existence of a saved policy."""
    scope = _CURRENT.get()
    if (method not in ("weight_program", "weight_clear_context", "connected_mini_factor") or scope is None or scope.method != method
            or scope.brain() is not brain):
        raise PermissionError("Connected Mini private weight work needs its exact Main-issued unlearning request")
    fence = scope.require(exact_file=True)
    if not permits_brain(brain, fence):
        raise PermissionError("Connected Mini private weight work lost its original source scope")
    return fence


__all__ = ["begin_private_operation", "private_operation_request", "permits_brain", "require_private_source_cleanup",
    "require_private_mini_weight_operation"]
