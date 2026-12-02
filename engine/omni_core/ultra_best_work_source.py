"""Issued read-only working-source custody for private Ultra forward waves.

An issued timing frame receives no publish/fork-working-stream API. Its
source reader freezes the original accepted CAS owner until the frame retires.
Each genuine result separately retains that source through cortical adoption
or discard, including after the pure forward has returned to its sampler.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
import weakref

from .whole_path_execution import digest


_KEY = object()
_ISSUED = weakref.WeakKeyDictionary()
_ISSUED_LOCK = threading.RLock()
_RETAINED = set()


class UltraWaveWorkingCleanupError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.cleanup_error = owner, cause
        super().__init__("Ultra wave retains its original working-source reader/metadata cleanup")


def _require_activity(root, activity, record):
    from .ultra_native_cortical_runtime import UltraGenerationActivity
    if (type(activity) is not UltraGenerationActivity or activity.root() is not root or activity._closed
            or activity._retired or activity._phase is not None
            or activity.source_namespace != record["namespace"]
            or activity.source_prefix != tuple(identity for _token, identity in record["prefix"])):
        raise ValueError("Ultra wave activity lost its original accepted prompt/source identity")


class _WorkingSourcePin:
    def __init__(self, key, source, root, activity=None):
        from .ultra_working_continuation import UltraWorkingSource
        if key is not _KEY or type(source) is not UltraWorkingSource:
            raise TypeError("working-source reader requires its original typed source issuer")
        self.source, self.owner, self.root = source, source.owner, root
        self.closed = True
        with self.owner._lock:
            source.validate(root)
            record = source.record()
            if activity is not None: _require_activity(root, activity, record)
            self.record = record
            self.owner._wave_readers += 1
            self.closed = False

    def require(self):
        if self.closed:
            raise RuntimeError("Ultra working-source reader has retired")
        with self.owner._lock:
            self.source.validate(self.root)
            if self.source.record() != self.record:
                raise RuntimeError("Ultra wave source record changed under its original reader")
        return self.source

    def close(self):
        if self.closed: return
        with self.owner._lock:
            if self.owner._wave_readers < 1:
                raise RuntimeError("Ultra working-source reader lost its actual accepted-owner count")
            self.owner._wave_readers -= 1
            self.closed = True

    def __enter__(self): self.require(); return self
    def __exit__(self, *_): self.close(); return False


class UltraWorkingWaveSource:
    """A process-local issued reader capsule, never an accepted publisher."""
    def __init__(self, key, source, root, activity):
        if key is not _KEY:
            raise TypeError("Ultra working wave source must be issued by its actual accepted owner")
        self._pin, self._lease, self._closed = None, None, False
        self._pin = _WorkingSourcePin(_KEY, source, root, activity)
        try:
            # The source owns the immutable token pairs. This new capsule
            # retains references and an explicit bounded metadata lifetime,
            # not another copied prompt, accepted activity or learned state.
            self._lease = source.owner.resources.acquire(8192 + len(source.prefix) * 64,
                "Ultra private wave working-source reader metadata")
            self._pin.require()
            with _ISSUED_LOCK:
                _ISSUED[self] = (weakref.ref(source), weakref.ref(root), digest(self._pin.record))
        except BaseException as operation:
            try: self.close()
            except BaseException as cleanup:
                cleanup.operation_error = operation
                raise cleanup from operation
            raise

    def require(self, root, activity=None):
        with _ISSUED_LOCK: issued = _ISSUED.get(self)
        if (self._closed or issued is None or self._pin is None
                or issued[0]() is not self._pin.source or issued[1]() is not root
                or digest(self._pin.record) != issued[2]):
            raise ValueError("Ultra timing frame lost its actual issued working-source reader")
        source = self._pin.require()
        if activity is not None: _require_activity(root, activity, self._pin.record)
        return source

    def close(self):
        if self._closed: return
        try:
            if self._lease is not None:
                self._lease.release()
                self._lease = None
            if self._pin is not None:
                self._pin.close()
                self._pin = None
            with _ISSUED_LOCK: _ISSUED.pop(self, None)
            self._closed = True
            _RETAINED.discard(self)
        except BaseException as error:
            _RETAINED.add(self)
            raise UltraWaveWorkingCleanupError(self, error) from error

    def __reduce_ex__(self, _protocol):
        raise TypeError("Ultra wave source readers are not serialized or adopted")

    def __del__(self):
        try: self.close()
        except BaseException: pass


def working_source_for_frame(frame, root, *, require_activity=True):
    from .generation_invocation import GenerationInvocation
    from .ultra_native_cortical_runtime import ACTIVITY_FIELD
    from .ultra_working_continuation import UltraWorkingSource
    if type(frame) is not GenerationInvocation:
        raise TypeError("Ultra wave needs its exact actual generation frame")
    source = vars(frame).get("ultra_working_source")
    capsule = vars(frame).get("ultra_working_wave_source")
    if source is None and capsule is None:
        return None
    activity = frame.state_for(root).get(ACTIVITY_FIELD) if require_activity else None
    if source is not None:
        if capsule is not None or type(source) is not UltraWorkingSource:
            raise ValueError("Ultra wave cannot combine or infer accepted-source authorities")
        source.validate(root)
        if require_activity: _require_activity(root, activity, source.record())
        return source
    if type(capsule) is not UltraWorkingWaveSource:
        raise ValueError("Ultra wave frame contains an unissued working-source capsule")
    return capsule.require(root, activity)


def inherit_working_wave_source(frame, original, root):
    from .ultra_native_cortical_runtime import ACTIVITY_FIELD
    source = working_source_for_frame(original, root)
    if source is None: return
    if vars(frame).get("ultra_working_source") is not None or vars(frame).get("ultra_working_wave_source") is not None:
        raise ValueError("Ultra timing fork cannot replace an existing accepted-source reader")
    activity = frame.state_for(root).get(ACTIVITY_FIELD)
    capsule = UltraWorkingWaveSource(_KEY, source, root, activity)
    frame.ultra_working_wave_source = capsule


@contextmanager
def fork_source_scope(request):
    source = working_source_for_frame(request.invocation, request.decoder)
    if source is None:
        yield
    else:
        with _WorkingSourcePin(_KEY, source, request.decoder,
                request.invocation.state_for(request.decoder).get("last_generation_ultra_activity")):
            yield


def retain_working_trial_source(root, activity):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    if frame is None: return None
    source = working_source_for_frame(frame, root)
    return None if source is None else _WorkingSourcePin(_KEY, source, root, activity)


def working_source_contract(frame, root, portable_activity):
    source = working_source_for_frame(frame, root)
    if source is None: return None
    owner = source.owner
    with _WorkingSourcePin(_KEY, source, root), owner._lock:
        def signature():
            activity = owner.activity
            return (owner.revision, owner.epoch, owner.recent_spans, owner._completed,
                None if activity is None else (id(activity), activity._revision, portable_activity(activity)))
        before = signature()
        accepted = None if before[-1] is None else before[-1][2]
        result = {"sourceObject": str(id(source)), "ownerObject": str(id(owner)), "source": source.record(),
            "recentSpansSha256": digest(owner.recent_spans), "completedSha256": digest(owner._completed),
            "acceptedActivitySha256": accepted}
        if signature() != before:
            raise RuntimeError("Ultra canonical working source changed during complete wave proof")
        return result


from .exact_prefix_reuse import register_native_pure_helpers as _register_ultra_wave_source
_register_ultra_wave_source(globals())
