"""Measured temporary geometry on the original Connected Mini capture lease."""
from dataclasses import dataclass
from hashlib import sha256
import math
import re
import time

from .mini_connected_learning import _mounted_graph


_FORMAT = "omni-mini-connected-capture-configure"
_WORKING_FORMAT = "omni-mini-connected-working-capture-configure"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SAFE = (1 << 53) - 1
_SHAPE = {"mode", "width", "height", "fps"}
_DURATION = {"fallback": 15000, "balanced": 30000, "high": 60000, "native": 120000}


def _positive(value):
    return type(value) is int and 1 <= value <= _SAFE


def configure_envelope(capture, width, height, fps):
    native = (capture.get("sourceNativeWidth", width), capture.get("sourceNativeHeight", height),
              capture.get("sourceNativeFps", fps))
    benchmark = capture.get("benchmarkClass", "fallback")
    if (not all(_positive(value) for value in (width, height, fps, *native)) or type(benchmark) is not str
            or benchmark not in _DURATION or any(actual > bound for actual, bound in zip((width, height, fps), native, strict=True))):
        return None
    return (*native, width * height * fps, _DURATION[benchmark])


@dataclass(slots=True)
class _Control:
    identifier: str
    original: dict
    revision: int
    requested: dict
    unchanged_root: str | None = None
    deadline: float | None = None


def _geometry(owner):
    return {"mode": owner.snapshot_mode, "width": owner.width, "height": owner.height, "fps": owner.snapshot_fps}


def require_configured_packet(owner, *, active_reply=False):
    active = owner.configure_control
    if active is not None and active.unchanged_root is not None and (active_reply or active.deadline is None or
            owner.mount.root_sha256 != active.unchanged_root or "connectedExecution" in owner.mount.checkpoint.selected_root):
        raise ValueError("Connected Mini Working-only resolution waits for its exact quiescent measured handoff")
    if active is not None and active.deadline is not None and time.monotonic() >= active.deadline:
        raise ValueError("Connected Mini temporary capture settings expired; restore the original capture before sending frames")


def settle_mini_connected_configure(worker, brain, session, owner, params, *, cancelled):
    mount, _ = _mounted_graph(brain)
    control = params.get("control")
    basic = {"id", "sessionId", "kind", "source", "temporary", "requested", "state", "createdAt", "updatedAt"}
    if (owner is not getattr(brain, "_mini_connected_visual_owner", None) or owner.mount is not mount or owner.worker is not worker
            or owner.configure_envelope is None or params.get("storagePath") != owner.storage or params.get("sessionId") != session.session_id
            or set(params) != {"brainId", "storagePath", "sessionId", "control"} or type(control) is not dict
            or not basic <= control.keys() <= basic | {"actual", "reason"} or type(control["id"]) is not str
            or not _ID.fullmatch(control["id"]) or control["sessionId"] != session.session_id or control["kind"] != "configure"
            or control["source"] != "human" or control["temporary"] is not True):
        raise ValueError("Connected Mini Configure requires its original measured human capture owner")
    requested, state, key = control["requested"], control["state"], control["id"]
    working = session.retention == "working"
    if working and "connectedExecution" in mount.checkpoint.selected_root:
        raise ValueError("Connected Mini Working-only resolution cannot borrow a paused reply")
    max_width, max_height, max_fps, pixels, duration = owner.configure_envelope
    if (type(requested) is not dict or requested.keys() != _SHAPE | {"durationMs"}
            or requested["mode"] not in ("auto", "motion", "balanced", "detail")
            or not all(_positive(requested[field]) for field in ("width", "height", "fps", "durationMs"))
            or requested["width"] % 2 or requested["height"] % 2 or requested["width"] > max_width
            or requested["height"] > max_height or requested["fps"] > max_fps or requested["durationMs"] > duration
            or requested["width"] * requested["height"] * requested["fps"] > pixels):
        raise ValueError("Connected Mini Configure exceeds the original measured dimensions, duration or pixel rate")

    def stopped():
        return cancelled() or session.retired.is_set()

    with owner.packet(session):
        if stopped():
            raise InterruptedError("Connected Mini Configure stopped before publication")
        active, current, revision = owner.configure_control, _geometry(owner), session.capture_revision
        changed = state in ("applied", "reverted")
        if working and (requested["mode"] != current["mode"] or requested["fps"] != current["fps"]):
            raise ValueError("Connected Mini Working-only resolution preserves capture mode and frame rate")
        if state == "requested":
            if active is not None or owner.snapshot_burst is not None:
                raise ValueError("Finish the original Connected Mini capture control first")
            if working and all(requested[field] == current[field] for field in ("width", "height")):
                raise ValueError("Choose a different measured resolution for Connected Mini Working-only capture")
            active = _Control(key, current, revision, dict(requested), mount.root_sha256 if working else None)
        elif (type(active) is not _Control or active.identifier != key or active.requested != requested
              or state not in ("applied", "reverted", "cancelled", "rejected")
              or (active.deadline is not None) != (state == "reverted")):
            raise ValueError("Connected Mini Configure lost its original requested or applied capture control")
        if working and active.unchanged_root != mount.root_sha256:
            raise ValueError("Connected Mini Working-only resolution lost its original Root; Stop this session")
        selected = current
        if changed:
            selected = active.original if state == "reverted" else {field: requested[field] for field in _SHAPE}
            expected = {**selected, "revision": revision + 1,
                **({"durationMs": requested["durationMs"], "revertToRevision": active.revision} if state == "applied" else {})}
            actual = control.get("actual")
            if (revision >= _SAFE or type(actual) is not dict or actual != expected or
                    any(type(actual[field]) is not type(value) for field, value in expected.items())):
                raise ValueError("Connected Mini Configure cannot select a fallback or unmeasured capture geometry")
        elif "actual" in control:
            raise ValueError("Unapplied Configure cannot claim changed capture geometry")

        operation = sha256(f"{_FORMAT}\0{brain.brain_id}\0{session.session_id}\0{key}\0{state}".encode()).hexdigest()
        mount.require_checkpoint_authority(worker, brain, operation)
        proof = {"format": _WORKING_FORMAT if working else _FORMAT, "version": 1, "brainId": brain.brain_id, "sessionId": session.session_id,
            "controlId": key, "state": state, "previousCaptureRevision": revision, "captureRevision": revision + int(changed),
            "requested": requested, "geometry": selected, "rawPacketStored": False}
        decode_bytes = 24 * requested["width"] * requested["height"] if state == "requested" else 0
        with brain.resource_policy.reserve_ram(65536 + decode_bytes, "Connected Mini reviewed capture Configure"):
            if working:
                if cancelled():
                    raise InterruptedError("Connected Mini Working-only resolution stopped before its measured handoff")
                deadline = time.monotonic() + requested["durationMs"] / 1000. if state == "applied" else None
                if deadline is not None and not math.isfinite(deadline):
                    raise RuntimeError("Connected Mini lost its Working-only Configure deadline")
                with worker._observation_lock:
                    if session.retired.is_set():
                        raise InterruptedError("Connected Mini Working-only resolution stopped before its measured handoff")
                    if changed:
                        if owner.video is not None:
                            try:
                                owner.video.close()  # Raw windows never cross a geometry revision.
                                owner.video = None
                            except BaseException:
                                mount.retiring = True
                                raise
                        owner.width, owner.height = selected["width"], selected["height"]
                        session.capture_revision = revision + 1
                    if state == "applied":
                        active.deadline = deadline
                    owner.configure_control = active if state in ("requested", "applied") else None
                return {**proof, "retention": "working", "unchangedRootSha256": active.unchanged_root}

            from .brain import _iso_now

            if brain.conversation.entry_reference("trace", operation) is not None:
                raise ValueError("Connected Mini Configure receipt was already selected")
            try:
                if changed and owner.video is not None:
                    owner.video.close()  # No previous-revision raw frames in the new temporal window.
                    owner.video = None
                trace = {"id": operation, "kind": "connected-mini-live-capture-configure", "created_at": _iso_now(),
                    "attention_epoch": brain._attention_epoch(), "captureControl": proof}
                brain.conversation.append("trace", [trace])
                if brain.conversation.payload_by_id("trace", operation, learning=True) != trace:
                    raise RuntimeError("Connected Mini did not retain its exact Configure receipt")
                mount.commit_checkpoint(worker, brain, operation, cancelled=stopped)
                if changed:
                    owner.snapshot_mode, owner.width, owner.height, owner.snapshot_fps = (selected[field] for field in ("mode", "width", "height", "fps"))
                    session.capture_revision = revision + 1
                if state == "applied":
                    active.deadline = time.monotonic() + requested["durationMs"] / 1000.
                    if not math.isfinite(active.deadline):
                        raise RuntimeError("Connected Mini lost its temporary Configure deadline")
                owner.configure_control = active if state in ("requested", "applied") else None
                return {**proof, "selectedRootSha256": mount.root_sha256}
            except BaseException:
                mount.retiring = True
                raise
