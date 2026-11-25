"""Typed recent-source references in the same native slow publication.

Only recent spans/metadata ownership roll back. Accepted cortical activity,
source requests, completed invocation identity and Fresh-attention epoch do not.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from .ultra_working_continuation import UltraWorkingContinuation


_MAX = (1 << 53) - 1


class _Retirement:
    def __init__(self, owner, lease, payload=None):
        self.owner, self.lease, self.payload = owner, lease, payload

    def close(self):
        with self.owner._lock:
            if self.lease is not None:
                self.owner._retire(self.lease)
                self.lease = None
            self.owner.retry_cleanup()
            self.payload = None


@dataclass
class RecentStage:
    anchor: object
    lease: object
    committed: bool = False
    _retirement: object = None

    def close(self):
        if not self.committed and self.lease is not None:
            self._retirement = _Retirement(self.anchor.owner, self.lease)
            self.lease = None
        if self._retirement is not None:
            self._retirement.close()
            self._retirement = None


@dataclass
class RecentPublication:
    stage: RecentStage
    before: tuple
    after: tuple

    def apply(self):
        owner = self.stage.anchor.owner.__dict__
        owner["recent_spans"], owner["_lease"], owner["revision"] = self.after
        self.stage.committed = True

    def rollback(self):
        owner = self.stage.anchor.owner.__dict__
        owner["recent_spans"], owner["_lease"], owner["revision"] = self.before
        self.stage.committed = False

    def retirement(self): return _Retirement(self.stage.anchor.owner, self.before[1], self.before[0])


class UltraSlowRecent:
    def __init__(self, brain, owner):
        if type(owner) is not UltraWorkingContinuation or owner.root() is not brain.decoder:
            raise ValueError("slow recent source refs require the actual brain-owned accepted stream")
        self.brain, self.owner = brain, owner
        self.spans, self.epoch, self._lease, self.closed = None, None, None, False
        self._retirement = None

    @contextmanager
    def fence(self, name):
        if self.closed: raise RuntimeError("slow recent source anchor is closed")
        with self.owner._transition(name): yield

    def capture_locked(self):
        owner = self.owner
        if self._lease is not None or owner._phase is None:
            raise RuntimeError("slow recent capture requires its actual one-time owner transition")
        before = owner.revision, owner.epoch, owner.recent_spans
        size = owner._metadata_bytes() * 3 + 8192
        lease = owner.resources.acquire(size, "Ultra slow retained exact recent source references")
        self._lease = lease
        # The pre-admission covers this validation's temporary ordered pairs;
        # immutable scalar tuples are then retained under this independent lease.
        owner.recent_pairs(self.brain.recent_token_context, self.brain.recent_token_activity)
        from .ultra_working_continuation import _pairs
        self.spans = tuple((key, _pairs(values)) for key, values in owner.recent_spans)
        self.epoch = owner.epoch
        if (owner.revision, owner.epoch, owner.recent_spans) != before:
            raise ValueError("recent source changed during slow capture admission")

    def validate_original(self):
        if self.owner.epoch != self.epoch or self.owner.recent_spans != self.spans:
            raise ValueError("recent source references changed through the slow capture boundary")

    def stage_restore(self):
        if self.owner._phase is None or self.spans is None:
            raise RuntimeError("recent source recovery staging requires its actual captured owner transition")
        if self.owner.epoch != self.epoch:
            raise ValueError("slow rollback cannot undo a newer explicit Fresh attention boundary")
        lease = self.owner.resources.acquire(self.owner._metadata_bytes(self.spans),
            "Ultra prepaid original recent-token source metadata replacement")
        return RecentStage(self, lease)

    def plan(self, stage):
        owner = self.owner
        if (type(stage) is not RecentStage or stage.anchor is not self or stage.committed or stage.lease is None
                or owner._phase is None or owner._closed or owner.epoch != self.epoch
                or self.brain.__dict__.get("_ultra_working_continuation") is not owner):
            raise ValueError("recent source recovery lost its exact owner, epoch or prepared charge")
        if type(owner.revision) is not int or not 0 <= owner.revision < _MAX:
            raise ValueError("recent source restoration revision is exhausted")
        return RecentPublication(stage, (owner.recent_spans, owner._lease, owner.revision),
            (self.spans, stage.lease, owner.revision + 1))

    def close(self):
        if self.closed: return
        if self._lease is not None:
            self._retirement = _Retirement(self.owner, self._lease, self.spans)
            self._lease = None
        if self._retirement is not None:
            self._retirement.close()
            self._retirement = None
        self.spans, self.closed = None, True


def capture_recent(brain):
    owner = brain.__dict__.get("_ultra_working_continuation")
    return None if owner is None else UltraSlowRecent(brain, owner)


__all__ = ["UltraSlowRecent", "RecentStage", "RecentPublication", "capture_recent"]
