"""Selected solo-Mini Root boundary for one actual live sensory observation."""
from contextvars import ContextVar
import threading

import torch

from .mini_native_host import MiniNativeHost
from .root_metadata_publication import observe_root_metadata_publication


_ACTIVE = ContextVar("omni_mini_live_packet", default=None)
_ACK = "_mini_live_packet_committed_result"
_MEDIA = frozenset(("image", "audio", "video"))


def _host(brain):
    host = getattr(brain, "_mini_native_host", None)
    if (type(host) is not MiniNativeHost or brain.memory is not host.memory
            or brain.core_pager is not host.memory.pager or brain.resource_policy is not host.memory.policy
            or any(getattr(brain, name) is not getattr(host.forest, name)
                   for name in ("decoder", "modalities", "memory_bridge", "liquid", "router", "idea_adapter"))):
        raise ValueError("Mini live perception must use its original native owners")
    return host


class _LivePacket:
    def __init__(self, brain, host, packet, turn):
        self.brain, self.host, self.payload = brain, host, packet["payload"]
        self.turn = turn
        self.cancelled, self.thread = packet.get("cancelled"), threading.get_ident()
        self.session, self.sequence = packet["session_id"], packet["sequence"]
        self.modality, self.episode = packet["modality"], packet.get("episode_assembly_id", "")
        self.video_owner = None
        self.before = self.packet_sha = self.original_root_sha = None
        self.fate, self.publishing, self.committed = "not-attempted", False, False

    def matches_episode(self, identifier):
        if self.turn is not None:
            return self.turn.matches_episode(identifier)
        record = self.host.memory.assembly_by_id.get(identifier)
        return (record is not None and record.get("source") == "live-observation"
                and record.get("kind") == self.modality + "-perception")

    def require(self, brain):
        if (_ACTIVE.get() is not self or self.brain is not brain or self.thread != threading.get_ident()
                or _host(brain) is not self.host):
            raise RuntimeError("Mini live perception lost its original native packet scope")

    def check_stop(self, boundary):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("live capture retired before " + boundary)

    def bind_video_owner(self, owner):
        if self.video_owner is not None:
            if self.video_owner is not owner:
                raise RuntimeError("Mini live video changed its original frame owner")
            return
        with owner._lock:
            existing = owner._sessions.get(self.session)
            if existing is not None:
                window = existing[0]
                with window._lock:
                    previous = window._last_sequence
                    # Unlike a working-frame retry, this queue's prior live
                    # stamps survived actual neural selection. Do not replay.
                    if previous is not None and self.sequence <= previous:
                        raise ValueError("Mini live video sequence must increase")
                    if previous is not None and not self.episode:
                        raise ValueError("Mini live video continuation requires its existing sensory episode")
        self.video_owner = owner

    def begin(self, brain, payload, packet_sha):
        from .mini_application_checkpoint import mini_execution_source
        from .unlearning_fence import reject_source
        from .whole_brain_catalog import InspectionScratch, read_owned_json

        self.require(brain)
        if self.before is not None or payload is not self.payload:
            raise ValueError("Mini live perception cannot borrow or repeat its decoded packet")
        reject_source(brain, hashes=(packet_sha,))
        checksum = brain.parameter_checksum()
        receipt = mini_execution_source(brain, checksum)
        with InspectionScratch(brain.resource_policy.reserve_ram) as scratch:
            selected, root_sha = read_owned_json(brain.engine_path, "brain.json", admit=scratch.admit,
                                                 cancelled=self.cancelled)
        if (selected.get("brain_id") != brain.brain_id or selected.get("mutable_state") != brain.mutable_state_manifest
                or selected.get("mini_application_checkpoint") != receipt):
            raise ValueError("Mini live perception began outside its original selected checkpoint")
        self.check_stop("admission")
        if self.turn is not None:
            self.turn.require_owner()
            self.turn.require_root(selected)
            self.turn.admitted = True
        self.before, self.packet_sha, self.original_root_sha = checksum, packet_sha, root_sha

    def publish(self, observation, event):
        brain = self.brain
        self.require(brain)
        identifier = observation.get("assemblyId")
        if (self.before is None or not identifier or not self.matches_episode(identifier)
                or self.episode and self.episode != identifier
                or (observation["packetSha256"], observation["sessionId"], observation["sequence"], observation["modality"])
                   != (self.packet_sha, self.session, self.sequence, self.modality)):
            raise RuntimeError("Mini live perception returned without its actual admitted sensory assembly")
        self.check_stop("checkpoint publication")
        if self.turn is not None:
            self.turn.require_owner()
            self.turn.stage()
            if self.turn.resume_boundary is not None:
                # The live decoder still owns the next token's RNG and
                # conditioning frontier. Only its joint cursor/Root save
                # may choose this tentative observation and its audit row.
                self.turn.stage_resume(self.original_root_sha, event, video_owner=self.video_owner)
                return
        callback = (lambda _proof: None) if self.turn is None else self.turn.acknowledge
        with observe_root_metadata_publication(brain, callback) as witness:
            self.publishing = True
            try:
                brain._save_observed_neural_boundary(self.before, "live-neural:" + self.packet_sha)
            except Exception as error:
                # A post-Root convenience-pointer failure is not permission
                # to train this packet twice. Never suppress unknown custody.
                if witness.fate() != "selected" or not witness.acknowledged or getattr(error, "retirement_owner", None) is not None:
                    raise
            finally:
                self.publishing = False
                self.fate = witness.fate()
            if self.fate != "selected" or not witness.acknowledged:
                raise RuntimeError("Mini live perception has no actual selected Root acknowledgement")
        self.committed = True
        try:
            brain.events.append("live-observation", event)
        except Exception:
            # The audit log is operational, not another neural commit.
            # Failure to log must not retry an already selected observation.
            pass


def integrate_mini_live_packet(method, brain, current, *args, **packet):
    """Run the stock capture as a working cue or one owned native commit."""
    host = _host(brain)
    if getattr(brain, "_native_execution_restore_required", False):
        raise RuntimeError("Mini live perception requires reload of the selected native checkpoint")
    if type(packet.get("payload")) is not bytes:
        raise ValueError("Mini live perception requires its exact immutable packet bytes")
    retention = packet.get("retention", "neural")
    if retention not in ("working", "neural"):
        raise ValueError("live retention must be working or neural")
    if _ACTIVE.get() is not None:
        raise RuntimeError("Mini live perception cannot overlap another native packet boundary")
    with torch.no_grad():
        if retention == "working":
            return method(brain, current, *args, **packet)
        from .mini_active_live_learning import borrow_mini_live_turn
        turn = borrow_mini_live_turn(brain, packet)
        if (packet.get("modality") not in _MEDIA
                or turn is None and (current is not None or packet.get("seed_episode", True) is not True)
                or turn is not None and packet.get("seed_episode") is not False):
            raise ValueError("Mini neural retention requires a standalone live image, audio or video packet, or its owned active chat")
        brain.__dict__.pop(_ACK, None)
        live = _LivePacket(brain, host, packet, turn)
        if live.episode and not live.matches_episode(live.episode):
            raise ValueError("Mini live continuation requires its existing same-modality sensory episode")
        scope = _ACTIVE.set(live)
        try:
            result = method(brain, current, *args, **packet)
            if turn is not None and turn.resume_root_sha is not None:
                return result  # The Worker owes the original deferred ACK.
            if not live.committed:
                raise RuntimeError("Mini live perception returned before its checkpoint selection")
            brain.__dict__[_ACK] = result[0]
            return result
        except BaseException as error:
            if not live.committed and live.before is not None:
                # A native memory, router or replay edit may already have
                # occurred. Only retiring the warm owner and reopening the
                # actual selected Root can safely resume. No in-place reinit.
                brain._native_execution_restore_required = True
                error.mini_live_packet_root_fate = live.fate
            if not live.committed and live.video_owner is not None:
                # The stock frame owner admits encoded bytes before learning.
                # An unselected frame must not enter the next learned window.
                try:
                    live.video_owner.close_session(live.session)
                except BaseException as cleanup:
                    brain._native_execution_restore_required = True
                    error.mini_live_packet_root_fate = live.fate
                    error.mini_live_video_cleanup_error = cleanup
            if turn is not None and turn.resume_boundary is not None:
                turn.retire_resume()
            raise
        finally:
            _ACTIVE.reset(scope)


def current_mini_neural_video(brain):
    live = _ACTIVE.get()
    if live is None or live.modality != "video":
        return None
    live.require(brain)
    return live


def begin_mini_live_admission(brain, payload, packet_sha):
    live = _ACTIVE.get()
    if live is None:
        raise RuntimeError("Mini sensory admission needs its exact standalone packet scope")
    live.begin(brain, payload, packet_sha)
    return live


def require_mini_live_publication(brain, proof):
    """Check Stop and the original source after staging, before Root replace."""
    live = _ACTIVE.get()
    if live is None:
        from .mini_active_live_learning import _RESUME_PACKET_SLOT
        turn = brain.__dict__.get(_RESUME_PACKET_SLOT)
        if turn is None:
            return
        from .mini_live_resume_boundary import current_mini_resume_boundary
        boundary = current_mini_resume_boundary(brain)
        original = proof.before_selected
        if (boundary is None or boundary is not turn.resume_boundary or not boundary.publishing
                or boundary.pending_turn is not turn or proof.root is not brain or original is None
                or original[1][1] != turn.resume_root_sha):
            raise RuntimeError("Mini resumed capture needs its original joint cursor and Root selection")
        if not turn.inbox.current() or turn.session.retired.is_set():
            raise InterruptedError("live capture retired before Root selection")
        boundary.pending_turn.require_owner()
        return
    live.require(brain)
    original = proof.before_selected
    if not live.publishing or proof.root is not brain or original is None or original[1][1] != live.original_root_sha:
        raise RuntimeError("Mini live Root selection changed its original checkpoint")
    live.check_stop("Root selection")
    if live.turn is not None:
        live.turn.require_owner()


def consume_mini_live_packet_ack(brain, observation):
    _host(brain)
    if brain.__dict__.pop(_ACK, None) is not observation:
        raise RuntimeError("Worker live perception has no original selected Mini Root acknowledgement")
