"""One human current-resolution capture burst on the exact mounted session."""
from dataclasses import dataclass
from hashlib import sha256
import re

from .mini_connected_learning import _mounted_graph


_FORMAT = "omni-mini-connected-snapshot-control"
_WORKING_FORMAT = "omni-mini-connected-working-snapshot-control"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SAFE = (1 << 53) - 1


@dataclass(slots=True)
class _Burst:
    identifier: str
    revision: int
    count: int
    interval: int
    unchanged_root: str | None = None
    reply_inbox: object = None
    accepted: int = 0
    digest: str = "0" * 64

    def note(self, receipt_id, content):
        self.digest = sha256(f"{self.digest}\0{receipt_id}\0{content}".encode("ascii")).hexdigest()
        self.accepted += 1


def snapshot_packet(owner, session, modality, settings, *, active_scope=None):
    """No video geometry or permission changes; authenticate the next real frame."""
    fields = {"observationControlId", "burstIndex", "burstCount"}
    burst = owner.snapshot_burst
    working = session.retention == "working"
    if not fields.intersection(settings):
        if working and burst is not None:
            raise ValueError("Connected Mini active Working-only snapshot accepts only its original burst packets")
        return None
    if (type(burst) is not _Burst or modality != "video" or not fields <= settings.keys() or
            settings["observationControlId"] != burst.identifier or settings.get("resolutionMode") != "current"
            or burst.unchanged_root != (owner.mount.root_sha256 if working else None)
            or burst.reply_inbox is not (None if active_scope is None else active_scope.inbox)
            or active_scope is not None and not active_scope.ordinary_snapshot
            or type(settings["burstIndex"]) is not int or type(settings["burstCount"]) is not int
            or burst.revision != session.capture_revision or settings["burstIndex"] != burst.accepted
            or settings["burstCount"] != burst.count or burst.accepted >= burst.count):
        raise ValueError("Connected Mini snapshot packet has no exact requested current-resolution burst position")
    return burst


def discard_reply_snapshot(worker, owner, inbox):
    """A partial batch cannot escape to a new reply or to the quiescent lane."""
    with worker._observation_lock:
        burst = owner.snapshot_burst
        if type(burst) is _Burst and burst.reply_inbox is inbox:
            owner.snapshot_burst = None


def settle_mini_connected_snapshot(worker, brain, session, owner, params, *, cancelled, active_scope=None):
    mount, _ = _mounted_graph(brain)
    control = params.get("control")
    basic = {"id", "sessionId", "kind", "source", "temporary", "requested", "state", "createdAt", "updatedAt"}
    if (owner is not getattr(brain, "_mini_connected_visual_owner", None) or owner.mount is not mount or owner.worker is not worker
            or not owner.snapshot_limit or params.get("storagePath") != owner.storage or params.get("sessionId") != session.session_id
            or set(params) != {"brainId", "storagePath", "sessionId", "control"} or type(control) is not dict
            or not basic <= control.keys() <= basic | {"actual", "reason"} or type(control["id"]) is not str
            or not _ID.fullmatch(control["id"]) or control["sessionId"] != session.session_id or control["kind"] != "snapshot"
            or control["source"] != "human" or control["temporary"] is not True):
        raise ValueError("Connected Mini only admits a human current-resolution snapshot on its exact live session")
    identifier, state, requested = control["id"], control["state"], control["requested"]
    working = session.retention == "working"
    if active_scope is not None:
        from .mini_connected_working_capture import _ActiveChatCapture

        if (type(active_scope) is not _ActiveChatCapture or not working or not active_scope.ordinary_snapshot
                or active_scope.session is not session or active_scope.brain is not brain or active_scope.worker is not worker
                or active_scope.item.operation != "resolve_observation_control" or active_scope.require() is not mount):
            raise ValueError("Connected Mini snapshot control has another ordinary Working-only reply owner")
    reply_inbox = None if active_scope is None else active_scope.inbox
    if working and "connectedExecution" in mount.checkpoint.selected_root:
        raise ValueError("Connected Mini Working-only snapshots cannot borrow a saved or running turn")
    if (state not in ("requested", "applied", "rejected", "cancelled") or type(requested) is not dict
            or set(requested) != {"resolutionMode", "burstCount", "intervalMs"} or requested["resolutionMode"] != "current"
            or type(requested["burstCount"]) is not int or not 1 <= requested["burstCount"] <= owner.snapshot_limit
            or type(requested["intervalMs"]) is not int or not 1 <= requested["intervalMs"] <= _SAFE):
        raise ValueError("Connected Mini snapshot control does not match its bounded current-resolution request")
    count, interval = requested["burstCount"], requested["intervalMs"]

    def stopped():
        return cancelled() or session.retired.is_set()

    with owner.packet(session):
        if stopped():
            raise InterruptedError("Connected Mini snapshot stopped before its control commit")
        burst = owner.snapshot_burst
        if state == "requested":
            if burst is not None or owner.configure_control is not None:
                raise ValueError("Finish the original Connected Mini capture control first")
            burst = _Burst(identifier, session.capture_revision, count, interval, mount.root_sha256 if working else None, reply_inbox)
        elif type(burst) is not _Burst or (burst.identifier, burst.revision, burst.count, burst.interval) != (
                identifier, session.capture_revision, count, interval):
            raise ValueError("Connected Mini snapshot completion has no exact active original request")
        if burst.reply_inbox is not reply_inbox:
            raise ValueError("Connected Mini snapshot cannot move to another reply or idle capture")
        if working and burst.unchanged_root != mount.root_sha256:
            raise ValueError("Connected Mini Working-only snapshot lost its original unchanged Root; Stop this session")
        if state == "applied":
            actual = control.get("actual")
            expected = {"mode": owner.snapshot_mode, "width": owner.width, "height": owner.height,
                "resolutionMode": "current", "burstCount": count, "intervalMs": interval, "revision": session.capture_revision}
            if owner.snapshot_fps is not None:
                expected["fps"] = owner.snapshot_fps
            if (type(actual) is not dict or actual != expected or any(type(actual[key]) is not type(value) for key, value in expected.items())
                    or burst.accepted != count):
                raise ValueError("Connected Mini snapshot cannot complete until all original burst frames were selected")
        elif "actual" in control:
            raise ValueError("Unapplied Connected Mini snapshot cannot claim measured actual capture changes")

        operation = sha256(f"{_FORMAT}\0{brain.brain_id}\0{session.session_id}\0{identifier}\0{state}".encode()).hexdigest()
        if active_scope is None:
            mount.require_checkpoint_authority(worker, brain, operation)
        elif active_scope.require_root() != burst.unchanged_root:
            raise ValueError("Connected Mini snapshot has another selected Root on this reply")
        proof = {"format": _WORKING_FORMAT if working else _FORMAT, "version": 1, "brainId": brain.brain_id, "sessionId": session.session_id,
            "controlId": identifier, "state": state, "captureRevision": session.capture_revision, "resolutionMode": "current",
            "width": owner.width, "height": owner.height, "requestedFrames": count, "intervalMs": interval,
            "acceptedFrames": burst.accepted, "framesSha256": burst.digest, "rawPacketStored": False}
        with brain.resource_policy.reserve_ram(65536, "Connected Mini snapshot control receipt"):
            if working:
                if cancelled():
                    raise InterruptedError("Connected Mini Working-only snapshot stopped before its temporary acknowledgement")
                with worker._observation_lock:
                    if session.retired.is_set():
                        raise InterruptedError("Connected Mini Working-only snapshot stopped before its temporary acknowledgement")
                    owner.snapshot_burst = burst if state == "requested" else None
                    if reply_inbox is not None:
                        if state == "requested":
                            reply_inbox._mini_working_snapshot_owner = owner
                        else:
                            vars(reply_inbox).pop("_mini_working_snapshot_owner", None)
                return {**proof, "retention": "working", "unchangedRootSha256": burst.unchanged_root,
                    **({"activeChat": active_scope.receipt()} if active_scope is not None else {})}
            from .brain import _iso_now

            if brain.conversation.entry_reference("trace", operation) is not None:
                raise ValueError("Connected Mini snapshot control was already selected")
            try:
                trace = {"id": operation, "kind": "connected-mini-live-snapshot-control", "created_at": _iso_now(),
                    "attention_epoch": brain._attention_epoch(), "captureControl": proof}
                brain.conversation.append("trace", [trace])
                if brain.conversation.payload_by_id("trace", operation, learning=True) != trace:
                    raise RuntimeError("Connected Mini did not retain its original snapshot control receipt")
                mount.commit_checkpoint(worker, brain, operation, cancelled=stopped)
                owner.snapshot_burst = burst if state == "requested" else None
                return {**proof, "selectedRootSha256": mount.root_sha256}
            except BaseException:
                mount.retiring = True
                raise
