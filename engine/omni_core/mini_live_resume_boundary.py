"""Select one real retained Mini sensory effect and its exact token cursor together."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident


_ACTIVE = ContextVar("omni_retained_mini_live_boundary", default=None)


class _ResumeBoundary:
    def __init__(self, worker, brain, request_id, manifest):
        self.worker, self.brain, self.request_id, self.thread = worker, brain, str(request_id or ""), get_ident()
        self.turn_id = manifest["frontier"]["turnId"]
        self.checkpoint_id = manifest["checkpointId"]
        self.accepting = self.publishing = False
        self._deferred = None

    @property
    def pending(self):
        return self._deferred is not None

    @property
    def pending_turn(self):
        return self._deferred[0] if self.pending else None

    def require(self):
        if _ACTIVE.get() is not self or get_ident() != self.thread or self.worker.brains.get(self.brain.brain_id) is not self.brain:
            raise RuntimeError("Mini resumed capture lost its original request owner")
        with self.worker._active_request_lock:
            if self.worker._active_request != ("resume_chat", self.request_id):
                raise RuntimeError("Mini resumed capture lost its actual Worker Resume request")

    @contextmanager
    def condition(self):
        self.require()
        if self.accepting or self.pending:
            raise RuntimeError("Mini resumed capture cannot stack another observation")
        self.accepting = True
        try:
            yield
        finally:
            self.accepting = False

    def defer(self, turn, deliver, abandon):
        self.require()
        if self.pending or not self.accepting or turn.brain is not self.brain or turn.turn_id != self.turn_id:
            raise RuntimeError("Mini resumed capture may stage only one packet at the real pre-forward boundary")
        self._deferred = (turn, deliver, abandon)

    def abandon(self, error):
        if self._deferred is not None:
            _, _, abandon = self._deferred
            self._deferred = None
            abandon(error)

    def select(self, context, cursor, continuation, save):
        from .root_metadata_publication import observe_root_metadata_publication

        self.require()
        if not self.pending or cursor.cache is not None or context["turn_id"] != self.turn_id:
            raise RuntimeError("Mini resumed capture needs the exact pending bias and a retired old cache")
        turn, deliver, _ = self._deferred
        turn.require_owner()
        pending = cursor.resumed_conditioning
        if (type(pending) is not dict or turn.binding not in pending.get("observationBindings", ())
                or pending.get("memoryBias") is not cursor.memory_bias):
            raise ValueError("Mini resumed cursor did not retain the exact packet conditioning")
        selected_id = None

        def acknowledge(proof):
            nonlocal selected_id
            metadata = proof.metadata
            record = metadata.get("native_execution")
            if (type(record) is not dict or record["checkpointId"] == self.checkpoint_id
                    or record["frontier"]["turnId"] != self.turn_id
                    or record["frontier"]["inputSha256"] != context["input_sha256"]
                    or record["binding"]["mutable"] != metadata.get("mutable_state")):
                raise ValueError("Mini retained packet did not select its own replacement cursor")
            turn.acknowledge(proof)
            selected_id = record["checkpointId"]

        with observe_root_metadata_publication(self.brain, acknowledge) as witness:
            self.publishing = True
            try:
                saved = save(context, cursor, continuation, inline_mini_capture=True)
                if witness.fate() != "selected" or not witness.acknowledged or selected_id != saved["resume"]["checkpointId"]:
                    raise RuntimeError("Mini resumed packet lost actual cursor-and-Root selection")
            except BaseException as error:
                error.mini_live_packet_root_fate = witness.fate()
                self.abandon(error)
                raise
            finally:
                self.publishing = False
        self.checkpoint_id = selected_id
        try:
            self.brain._owned_activity_clock().resume()  # Internal checkpoint, not a user Pause.
            deliver()
        except BaseException as error:
            error.mini_live_packet_root_fate = "selected"
            self.abandon(error)
            raise
        self._deferred = None


def current_mini_resume_boundary(brain):
    value = _ACTIVE.get()
    if value is None or value.brain is not brain:
        return None
    value.require()
    return value


@contextmanager
def own_mini_resume_boundary(worker, brain, request_id, manifest, payload):
    from .generation_cursor import NativeGenerationCursor

    if (getattr(brain, "_mini_native_host", None) is None or type(payload.get("cursor")) is not NativeGenerationCursor
            or manifest.get("phase") != "single-pass" or manifest["frontier"].get("phase") != "native-text-token-boundary"
            or "miniSource" not in manifest.get("binding", {}) or manifest["binding"]["mutable"] != brain.mutable_state_manifest):
        yield None
        return
    if _ACTIVE.get() is not None:
        raise RuntimeError("Mini retained Resume cannot borrow another capture scope")
    value = _ResumeBoundary(worker, brain, request_id, manifest)
    token = _ACTIVE.set(value)
    try:
        value.require()
        try:
            yield value
        except BaseException as error:
            value.abandon(error)
            raise
        if value.pending:
            error = RuntimeError("Mini Resume ended before its staged capture reached an exact token boundary")
            value.abandon(error)
            raise error
    finally:
        _ACTIVE.reset(token)
