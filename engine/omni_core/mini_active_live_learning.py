"""One observed Mini sensation on the canonical, already accepted Chat turn."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import threading


_FORMAT = "omni-mini-active-live-sensory-v1"
_TURN_PACKET = ContextVar("omni_mini_live_turn_packet", default=None)
_RESUME_PACKET_SLOT = "_mini_pending_resume_sensory_packet"


class MiniLivePacketAlreadySelected(ValueError):
    """A cold transport retry cannot repeat an already selected effect."""


@dataclass(frozen=True, slots=True)
class _SelectedCaptureOrder:
    source: tuple
    sequence: int
    timestamp: float


def _digest(*parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _source_envelope(mime, settings):
    data = json.dumps([mime.strip().lower(), settings], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class _TurnPacket:
    def __init__(self, worker, inbox, brain, item, session, payload, data, modality, episode, step):
        from .mini_live_packet_learning import _host
        self.worker, self.inbox, self.brain, self.host = worker, inbox, brain, _host(brain)
        self.item, self.session, self.data, self.episode = item, session, data, episode
        self.turn_id, self.thread = inbox.owner[1], threading.get_ident()
        revision, sequence = payload["captureRevision"], payload["sequence"]
        session_id = item.session_id
        # A settings revision updates the same registered device/session; it
        # does not restart that capture's monotonic sequence or clock.
        self.capture_source = (brain.brain_id, session_id, payload["permissionSha256"])
        self.trace_id = _digest(_FORMAT, brain.brain_id, self.turn_id, session_id, str(revision), str(sequence))
        identifier = _digest("omni-live-sensory-v1", brain.brain_id, self.turn_id, session_id,
                             str(sequence), str(revision), payload["packetSha256"])
        self.binding = {"observationId": identifier, "observationKind": "live-sensory", "sessionId": session_id,
            "sequence": sequence, "captureRevision": revision, "packetSha256": payload["packetSha256"],
            "episodeAssemblyId": episode, "generationStep": int(step)}
        self.trace = None
        self.resume_boundary = self.resume_root_sha = self.resume_event = self.resume_video_owner = None
        self.admitted = self.selected = self.used = False
        with worker._active_request_lock:
            resumed = worker._active_request == ("resume_chat", inbox.owner[2])
        if resumed:
            from .mini_live_resume_boundary import current_mini_resume_boundary
            boundary = current_mini_resume_boundary(brain)
            if boundary is None or boundary.worker is not worker or boundary.turn_id != self.turn_id:
                raise ValueError("Mini neural capture has no exact retained Resume boundary")
            if modality not in ("image", "audio", "video"):
                raise ValueError("Mini retained Resume neural capture requires an owned image, audio or video packet")
            if not boundary.accepting or boundary.pending:
                raise ValueError("Mini retained Resume capture needs the original pre-forward boundary")
            self.resume_boundary = boundary
        self.require_owner()
        receipt = next((value for value in brain.accepted_chat_inputs if value.get("turnId") == self.turn_id), None)
        if not receipt or receipt.get("inputProvenance") is not None or receipt.get("nativeAudioInput") is not None:
            raise ValueError("Mini neural capture requires its selected ordinary text input")
        self.input = brain._accepted_input_receipt(self.turn_id, receipt.get("inputSha256"))
        if (self.input is None or self.input["attentionEpoch"] != brain._attention_epoch()
                or brain.ingestion_checkpoints or not self.matches_episode(episode)):
            raise ValueError("Mini neural capture requires its current chat episode and no paused ingestion cursor")
        self.receipt = {"format": _FORMAT, "turnId": self.turn_id, "inputSha256": self.input["inputSha256"],
            "humanMessageId": self.input["humanMessageId"], "permissionSha256": payload["permissionSha256"],
            "modality": modality, "timestampMs": float(payload["timestampMs"]),
            "sourceEnvelopeSha256": _source_envelope(payload["mimeType"], payload.get("settings", {})), **self.binding}
        from .unlearning_fence import reject_source
        reject_source(brain, logical_ids=("trace:" + self.trace_id,), hashes=(self.binding["packetSha256"],), turn_ids=(self.turn_id,))
        existing = brain.conversation.payload_by_id("trace", self.trace_id, learning=True)
        if existing is not None:
            self.check_replay(existing)
        self.check_capture_order()

    def require_owner(self):
        from live_sensory_queue import capture_permission_hash
        from .brain_lease import BrainOwnerLease
        from .operation_auto_registry import PRIVATE_OPERATION
        worker, brain, inbox = self.worker, self.brain, self.inbox
        if PRIVATE_OPERATION.get():
            raise RuntimeError("private operation cannot admit a Mini live chat observation")
        request_method = "chat" if self.resume_boundary is None else "resume_chat"
        with worker._active_request_lock:
            if worker._active_request != (request_method, inbox.owner[2]):
                raise ValueError("Mini neural capture lost its original Chat or Resume request")
        if self.resume_boundary is not None:
            from .mini_live_resume_boundary import current_mini_resume_boundary
            boundary = current_mini_resume_boundary(brain)
            if (boundary is not self.resume_boundary
                    or not (boundary.accepting or boundary.pending_turn is self)):
                raise ValueError("Mini neural capture cannot borrow another retained Resume boundary")
        with worker._live_sensory_lock:
            owns_inbox = worker._live_sensory.get(inbox.owner[:2]) is inbox
        with worker._observation_lock:
            owns_session = (worker._observation_sessions.get(self.item.session_id) is self.session
                and self.session.capture_revision == self.binding["captureRevision"]
                and capture_permission_hash(self.session.permission) == self.capture_source[2])
        lease = worker._brain_leases.get(brain.brain_id)
        if (threading.get_ident() != self.thread or not owns_inbox or not owns_session or not inbox.current()
                or inbox.owner[0] != brain.brain_id or worker.brains.get(brain.brain_id) is not brain
                or self.item.operation != "observe_packet" or self.item.terminal or self.item.allocation is None
                or self.session.retention != "neural" or self.session.retired.is_set()
                or type(lease) is not BrainOwnerLease or lease.storage_path != brain.storage_path):
            raise ValueError("Mini neural capture lost its original active turn, session or Worker lease")
        lease.assert_exclusive()

    def matches_episode(self, identifier):
        record = self.host.memory.assembly_by_id.get(identifier)
        fingerprint = self.input["inputSha256"]
        expected = hashlib.sha256(("assembly:" + fingerprint).encode("ascii")).hexdigest()[:24]
        # An exactly matching assembly can have older provenance (for
        # example a starter word). The selected human row is this turn's proof.
        return (identifier == self.episode == expected and record is not None and record.get("fingerprint") == fingerprint)

    def require_root(self, metadata):
        if (metadata.get("brain_id") != self.brain.brain_id or type(metadata.get("accepted_chat_inputs")) is not list
                or self.input not in metadata["accepted_chat_inputs"]):
            raise ValueError("Mini live packet has another selected input owner")

    def require_selected_trace(self, metadata, trace):
        self.require_root(metadata)
        ledger = self.brain.conversation
        reference = ledger.entry_reference("trace", self.trace_id)
        head = metadata["conversation"]
        selected_head = ledger.connection.execute("SELECT row_sha256 FROM entries WHERE sequence=?", (head["headSequence"],)).fetchone()
        if (reference is None or reference["sequence"] > head["headSequence"] or selected_head != (head["headSha256"],)
                or ledger.payload_by_id("trace", self.trace_id, learning=True) != trace
                or reference["attentionEpoch"] != self.input["attentionEpoch"]):
            raise ValueError("Mini live capture receipt is outside the selected conversation head")

    def check_replay(self, existing):
        from .whole_brain_catalog import InspectionScratch, read_owned_json
        brain = self.brain
        with InspectionScratch(brain.resource_policy.reserve_ram) as scratch:
            metadata, _ = read_owned_json(brain.engine_path, "brain.json", admit=scratch.admit)
        if metadata.get("mutable_state") != brain.mutable_state_manifest:
            raise ValueError("Mini live capture retry lost its current selected checkpoint")
        self.require_selected_trace(metadata, existing)
        # The same capture may be received at another generation step on
        # retry. Its actual input/packet/permissions cannot change.
        previous = existing.get("liveSensory")
        if (existing.get("kind") != "chat-live-sensory-observed" or type(previous) is not dict
                or {k: v for k, v in previous.items() if k != "generationStep"}
                   != {k: v for k, v in self.receipt.items() if k != "generationStep"}):
            raise ValueError("selected Mini live capture coordinate has different packet evidence")
        self.check_capture_order(selected=previous)
        raise MiniLivePacketAlreadySelected("this exact Mini live packet was already selected")

    def check_capture_order(self, *, selected=None):
        """Recover order from an actual repeat, not an unverified packet claim."""
        session = self.session
        source = self.capture_source
        with self.worker._observation_lock:
            if self.worker._observation_sessions.get(source[1]) is not session or session.retired.is_set():
                raise ValueError("Mini live capture retired before checking its selected order")
            prior = getattr(session, "_mini_selected_capture_order", None)
            if prior is not None and (type(prior) is not _SelectedCaptureOrder or prior.source != source):
                raise ValueError("Mini live capture order has another original session or permission")
            if selected is not None:
                sequence, timestamp = selected["sequence"], selected["timestampMs"]
                if prior is not None:
                    sequence, timestamp = max(sequence, prior.sequence), max(timestamp, prior.timestamp)
                # This does not claim another volatile ACK/count. The original
                # sequence remains repeatable only as already selected DATA.
                session._mini_selected_capture_order = _SelectedCaptureOrder(source, sequence, timestamp)
            elif prior is not None:
                if self.binding["sequence"] <= prior.sequence:
                    raise ValueError("Mini live capture sequence must follow its recovered selected packet")
                if self.receipt["timestampMs"] < prior.timestamp:
                    raise ValueError("Mini live capture timestamp must not precede its recovered selected packet")

    def use(self, brain, packet):
        self.require_owner()
        if (self.used or brain is not self.brain or packet.get("payload") is not self.data
                or _source_envelope(packet["mime_type"], packet.get("settings", {})) != self.receipt["sourceEnvelopeSha256"]
                or (packet.get("session_id"), packet.get("sequence"), packet.get("modality"), packet.get("episode_assembly_id"))
                   != (self.binding["sessionId"], self.binding["sequence"], self.receipt["modality"], self.episode)):
            raise ValueError("Mini live capture lost its one exact request payload")
        self.used = True
        return self

    def stage(self):
        from .brain import _iso_now
        if self.trace is not None or not self.admitted:
            raise RuntimeError("Mini live chat receipt has no one admitted activity")
        self.trace = {"id": self.trace_id, "kind": "chat-live-sensory-observed", "liveSensory": self.receipt,
            "created_at": _iso_now(), "attention_epoch": self.input["attentionEpoch"]}
        self.brain.traces.append(self.trace)

    def acknowledge(self, proof):
        if proof.root is not self.brain or self.trace is None:
            raise RuntimeError("Mini live capture selected another Root")
        self.require_selected_trace(proof.metadata, self.trace)
        self.selected = True

    def stage_resume(self, root_sha, event, *, video_owner=None):
        if (self.resume_boundary is None or self.trace is None or self.resume_root_sha is not None
                or self.brain.__dict__.get(_RESUME_PACKET_SLOT) is not None):
            raise RuntimeError("Mini Resume cannot replace its original staged sensory packet")
        if self.receipt["modality"] == "video":
            from .ultra_live_video import UltraLiveVideoWindows
            if type(video_owner) is not UltraLiveVideoWindows or getattr(self.brain, "_mini_neural_live_video_windows", None) is not video_owner:
                raise ValueError("Mini Resume Video needs its actual retained neural frame owner")
        elif video_owner is not None:
            raise ValueError("only the original Mini Video packet owns a frame window")
        self.resume_video_owner = video_owner
        self.resume_root_sha, self.resume_event = root_sha, event
        self.brain.__dict__[_RESUME_PACKET_SLOT] = self

    def retire_resume(self):
        try:
            if not self.selected and self.resume_video_owner is not None:
                # A tentative frame may already have entered the transient
                # window. The original owner retains any failed lease cleanup.
                self.resume_video_owner.close_session(self.item.session_id)
            if self.selected and self.resume_event is not None:
                try:
                    self.brain.events.append("live-observation", self.resume_event)
                except Exception:
                    pass  # Operational logging is not another learned commit.
        finally:
            self.data = self.resume_event = self.resume_video_owner = None
            if self.brain.__dict__.get(_RESUME_PACKET_SLOT) is self:
                self.brain.__dict__.pop(_RESUME_PACKET_SLOT)


def prepare_mini_live_turn_packet(worker, inbox, brain, item, session, payload, data, modality, episode, step):
    return _TurnPacket(worker, inbox, brain, item, session, payload, data, modality, episode, step)


@contextmanager
def mini_live_turn_scope(value):
    value.require_owner()
    if _TURN_PACKET.get() is not None:
        raise RuntimeError("Mini live capture cannot borrow another turn packet")
    token = _TURN_PACKET.set(value)
    try:
        yield
    finally:
        _TURN_PACKET.reset(token)


def borrow_mini_live_turn(brain, packet):
    value = _TURN_PACKET.get()
    return None if value is None else value.use(brain, packet)
