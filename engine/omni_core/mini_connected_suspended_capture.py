"""Select one actual neural capture packet and the original Chat cursor together."""
from hashlib import sha256

import torch
from torch.nn.functional import normalize

from .mini_connected_execution_selection import FIELD, mini_connected_resumed_capture_owner


_FRAME_FIELD = "_mini_connected_neural_frame"
PAUSE_RECEIPT = "_mini_connected_visual_pause_receipt"


def _capture_profile(capture):
    source, modalities = capture.permission.get("source"), set(capture.modalities)
    if source in ("camera", "screen") and modalities and modalities <= {"image", "video"}:
        return "visual"
    if source == "microphone" and modalities == {"audio"}:
        return "audio"
    if source == "mixed" and "audio" in modalities and modalities & {"image", "video"} and modalities <= {"image", "video", "audio"}:
        return "mixed"
    return None


def effect_free_mini_capture_frontier(worker_state, continuation):
    """Use the authenticated and current native effect owners, not a prior final trace."""
    inbox = worker_state.get("inbox")
    ledger, activity = continuation.get("ledger"), continuation.get("activity")
    return (worker_state.get("actions") == [] and type(inbox) is dict
            and inbox.get("format") == "omni-chat-observation-frontier" and inbox.get("version") == 2
            and inbox.get("brainId") == worker_state.get("brainId") and inbox.get("turnId") == worker_state.get("turnId")
            and all(inbox.get(key) == [] for key in ("seen", "awaiting", "pending"))
            and all(inbox.get(key) == {} for key in ("expected", "receipts"))
            and continuation.get("phase") == "single-pass" and type(ledger) is dict
            and ledger.get("turnId") == worker_state.get("turnId") and ledger.get("actions") == {}
            and continuation.get("initialActions") == [] and type(activity) is dict and set(activity) == {"cue", "decisionIndex"})


def resumed_mini_capture_coordinates(worker, brain, inbox, manifest, payload):
    """Optional capture within the original warm Resume, never a new continuation authority."""
    from .generation_cursor import NativeGenerationCursor

    cursor, frontier = payload.get("cursor"), manifest.get("frontier")
    if (manifest.get("phase") != "single-pass" or type(cursor) is not NativeGenerationCursor or type(frontier) is not dict
            or not effect_free_mini_capture_frontier(manifest["worker"], payload["continuation"])
            or cursor.pending_activity is not None or cursor.exact_context_tokens is not None or cursor.exact_context_proof is not None):
        return None
    # A prior learned cue is allowed. The real decoder must use it and sample
    # past that saved coordinate before accepting another capture packet.
    conditioning = cursor.resumed_conditioning
    prior_observation = None
    if conditioning is not None and (type(conditioning) is not dict or set(conditioning) != {"memoryBias", "observationBindings"}
            or type(conditioning["observationBindings"]) is not list or len(conditioning["observationBindings"]) != 1
            or type(conditioning["observationBindings"][0]) is not dict
            or conditioning["observationBindings"][0].get("observationKind") != "live-sensory"):
        return None
    if conditioning is not None:
        prior_observation = conditioning["observationBindings"][0].get("observationId")
        if type(prior_observation) is not str or len(prior_observation) != 64:
            return None
    sampled = frontier.get("sampledTokens")
    if type(sampled) is not int or not 0 <= sampled < (1 << 53) or sampled != int(cursor.generated.shape[1]) - cursor.input_length:
        return None
    owner = mini_connected_resumed_capture_owner(worker, brain, inbox.owner[1], inbox.owner[2])
    if owner.selector[0] != frontier.get("checkpointId") or owner.input_sha256 != frontier.get("inputSha256"):
        raise ValueError("Connected Mini optional capture lost the original Resume selector")
    return owner, {"checkpointId": owner.selector[0], "manifestSha256": owner.selector[1],
        "rootSha256": owner.root_sha256, "sampledTokens": sampled}, prior_observation


class _SuspendedNeuralFrame:
    def __init__(self, worker, brain, inbox, item, owner, capture, step, profile, recorded, resume):
        self.worker, self.brain, self.inbox, self.item = worker, brain, inbox, item
        self.owner, self.capture, self.step = owner, capture, step
        self.mount, self.previous_root = owner.mount, owner.mount.root_sha256
        self.turn_id = inbox.owner[1]
        self.profile, self.recorded = profile, recorded
        self.resumed, self.previous_selection, self.prior_observation = (None, None, None) if resume is None else resume
        self.suspension = self.cursor = self.context = self._publish = self._cancelled = None
        self.trace = self.binding = None
        self.proved_selected = False

    def stopped(self):
        if (self.capture.retired.is_set() or self.inbox.session_retired(self.capture.session_id)
                or self.worker._cooperative_cancel.is_set() or (self._cancelled is not None and self._cancelled())):
            return True
        steering = self.suspension[1]
        return steering.requested.is_set() or steering.suspension_requested.is_set()

    def require_frozen(self):
        from .mini_connected_learning import _mounted_graph
        from .mini_connected_metal_acceleration import _ROUTING_FORWARD

        worker, brain, inbox, item, capture, owner = self.worker, self.brain, self.inbox, self.item, self.capture, self.owner
        mount, _ = _mounted_graph(brain)
        with worker._active_request_lock:
            active = worker._active_request == ("chat" if self.resumed is None else "resume_chat", inbox.owner[2])
        with worker._live_sensory_lock:
            original_inbox = worker._live_sensory.get(inbox.owner[:2]) is inbox
        with worker._observation_lock:
            original_capture = (worker._observation_sessions.get(capture.session_id) is capture and owner.session is capture)
        if (mount is not self.mount or mount.root_sha256 != self.previous_root or (FIELD in mount.checkpoint.selected_root) != (self.resumed is not None)
                or brain.device.type != "cpu" or _ROUTING_FORWARD.get() is not None
                or not active or not original_capture or not original_inbox or inbox.closed
                or getattr(inbox, _FRAME_FIELD, None) is not self or owner.snapshot_burst is not None
                or capture.retention != "neural" or capture.brain_id != brain.brain_id
                or self.profile != _capture_profile(capture) or (self.profile != "visual" and self.recorded is None)
                or item.operation != "observe_packet" or item.session_id != capture.session_id or item.terminal or item.allocation is None
                or self.suspension is None or self.suspension[1].request_id != inbox.owner[2]):
            raise ValueError("Connected Mini suspension cannot borrow another capture or original Chat")
        mount._require_frozen_suspension(worker, brain, *self.suspension)
        if self.resumed is not None and (mini_connected_resumed_capture_owner(worker, brain, self.turn_id, inbox.owner[2]) is not self.resumed
                or self.suspension[1] is not self.resumed.session or self.step <= self.previous_selection["sampledTokens"]):
            raise ValueError("Connected Mini capture needs the original Resume after real selected forward progress")
        if self.stopped():
            raise InterruptedError("Connected Mini neural capture retired at the original Chat boundary")
        return mount

    def require_recorder(self, mime, duration_ms, codec):
        recorded = self.recorded
        if (recorded is None or mime not in recorded["mimeTypes"] or duration_ms != recorded["durationMs"]
                or any(codec.get(field) != recorded[field] for field in ("artifactSha256", "binarySha256"))):
            raise ValueError("Connected Mini suspended capture lost its originally witnessed codec or clip duration")
        return {"mimeType": mime, "durationMs": duration_ms, "artifactSha256": recorded["artifactSha256"],
            "binarySha256": recorded["binarySha256"]}

    def commit(self, cursor, context, steering, publish, cancelled):
        from .connected_regions import _ConnectedInferenceCache
        from .mini_connected_live_visual import observe_mini_connected_visual

        self.suspension, self.cursor, self.context = (self.turn_id, steering), cursor, context
        self._publish, self._cancelled = publish, cancelled
        try:
            self.require_frozen()
            if (context.get("turn_id") != self.turn_id or context.get("single_pass_generation") is not True
                    or context.get("admitted_input") is None or type(context.get("pending_current_context")) is not dict
                    or context["admitted_input"] != self.brain._accepted_input_receipt(self.turn_id, context.get("input_sha256"))
                    or cursor.generated.shape[0] != 1 or int(cursor.generated.shape[1]) - cursor.input_length != self.step
                    or cursor.pending_activity is not None or cursor.resumed_conditioning is not None
                    or cursor.exact_context_tokens is not None or cursor.exact_context_proof is not None
                    or self.prior_observation is not None and not any(
                        row.get("observationId") == self.prior_observation for row in cursor.metadata.get("last_generation_sensory_observations", ()))
                    or cursor.cache is not None and type(cursor.cache) is not _ConnectedInferenceCache
                    or not self._cue(cursor.memory_bias)):
                raise ValueError("Connected Mini neural capture needs the original accepted, unconditioned pre-forward cursor")
            return observe_mini_connected_visual(self.worker, self.brain, self.capture, self.owner, self.item.payload(),
                self.worker._decode_observation_packet, cancelled=self.stopped, _suspended_frame=self)
        finally:
            self.cursor = self.context = self._publish = self._cancelled = None

    def _cue(self, value):
        return (type(value) is torch.Tensor and value.device.type == "cpu" and value.dtype == torch.float32
                and value.ndim in (1, 2) and value.numel() == self.brain.config.idea_dim
                and value.shape[-1] == self.brain.config.idea_dim and bool(torch.isfinite(value).all()))

    def retire_inference_cache(self):
        from .mini_connected_cursor_paging import _pagers

        self.require_frozen()
        if self.cursor.cache is not None:
            self.cursor.cache.close()
            self.cursor.cache = None
        if any(pager.status()["livePages"] for pager in _pagers(self.brain)):
            raise RuntimeError("Connected Mini original attention pages did not retire before neural capture")

    def stage_conditioning(self, observation, routed):
        self.require_frozen()
        if self.cursor.cache is not None or self.binding is not None:
            raise RuntimeError("Connected Mini neural packet still has incompatible attention or already staged its cue")
        sequence, checksum, revision = observation["sequence"], observation["packetSha256"], self.capture.capture_revision
        source = ("omni-live-sensory-v1", self.brain.brain_id, self.turn_id, self.capture.session_id, str(sequence), str(revision), checksum)
        self.binding = {"observationId": sha256("\0".join(source).encode()).hexdigest(), "observationKind": "live-sensory",
            "sessionId": self.capture.session_id, "sequence": sequence, "captureRevision": revision, "packetSha256": checksum,
            "episodeAssemblyId": observation["assemblyId"], "generationStep": self.step}
        stimulus = self.brain.liquid_state if self.brain.config.liquid_dynamics else routed
        conditioning = self.brain.idea_adapter(normalize(self.cursor.memory_bias + stimulus, dim=-1)).detach()
        if not self._cue(conditioning):
            raise ValueError("Connected Mini neural capture returned no exact original decoder cue")
        self.cursor.resumed_conditioning = {"memoryBias": conditioning, "observationBindings": [self.binding]}
        # Keep the original context counters except for the one actual new
        # observation. Reply finalization must not restore the pre-frame count.
        pending = self.context["pending_current_context"]
        self.context["pending_current_context"] = {**pending, "sensorySlots": self.brain.current_context["sensorySlots"],
            "updatedAt": self.brain.current_context["updatedAt"]}
        return {"turnId": self.turn_id, "inputSha256": self.context["input_sha256"],
            "requestId": self.inbox.owner[2], **self.binding,
            **({"previousSelection": self.previous_selection} if self.previous_selection is not None else {})}

    def select(self, trace):
        self.require_frozen()
        if self.binding is None or self.trace is not None or self._publish is None:
            raise RuntimeError("Connected Mini neural frame has no original Root-last publisher")
        self.trace = trace
        publish, self._publish = self._publish, None
        try:
            publish(self.stopped)
        finally:
            # Only the immutable cursor may carry the learned cue past this
            # frame's original RAM admission. No payload enters that cursor.
            self.cursor.resumed_conditioning = None

    def acknowledge(self, record, observation, capture_receipt):
        from .mini_connected_application_state import _open_selected_completed_turn_ledger, _selected_turn_payload
        from .mini_connected_execution_selection import read_mini_connected_execution_manifest

        mount, worker, capture = self.mount, self.worker, self.capture
        # The store verifies the immutable cursor; inspect the real selected
        # ledger as well, never the original mutable scratch trace.
        with _open_selected_completed_turn_ledger(self.brain) as (ledger, extent):
            current = mount.checkpoint.selected_root
            manifest = read_mini_connected_execution_manifest(self.brain.engine_path, current, self.brain.resource_policy)
            if (self.trace is None or manifest != record or record["phase"] != "single-pass"
                    or record["frontier"]["sampledTokens"] != self.step
                    or capture_receipt["selectedRootSha256"] != mount.root_sha256
                    or self.previous_selection is not None and (mount.root_sha256 == self.previous_selection["rootSha256"]
                        or record["checkpointId"] == self.previous_selection["checkpointId"])
                    or ledger is None or _selected_turn_payload(ledger, self.brain.resource_policy, extent,
                        "trace", self.trace["id"]) != self.trace):
                raise RuntimeError("Connected Mini selected neither the exact capture trace nor its original token continuation")
        self.proved_selected = True
        with worker._observation_lock:
            active = (worker._observation_sessions.get(capture.session_id) is capture and self.owner.session is capture
                and not capture.retired.is_set() and capture.capture_revision == self.binding["captureRevision"]
                and observation["sequence"] > capture.last_sequence and observation["timestampMs"] >= capture.last_timestamp_ms)
            if active:
                capture.last_sequence, capture.last_timestamp_ms = observation["sequence"], observation["timestampMs"]
                capture.episode_assembly_id = observation["assemblyId"]
                capture.packets_accepted += 1
                capture.bytes_accepted += observation["packetBytes"]
                session = worker._observation_session_payload(capture)
        previous = {"previousSelection": self.previous_selection} if self.previous_selection is not None else {}
        if active:
            self.inbox.finish(self.item, result={"session": session, "observation": observation, "actions": [],
                "sensoryBinding": self.binding, "connectedMiniCapture": {**capture_receipt,
                    "suspendedChat": record["frontier"], "replyConditioningUsed": False, **previous}})
        else:
            self.abandon(InterruptedError("capture stopped after its packet and Chat continuation were selected"))
        kind = "audio" if observation["modality"] == "audio" else "visual"
        return {"format": f"omni-mini-connected-neural-{kind}-pause", "version": 1, "requestId": self.inbox.owner[2],
            "sessionId": capture.session_id, "sequence": self.binding["sequence"],
            "captureRevision": self.binding["captureRevision"], "packetSha256": self.binding["packetSha256"],
            "receiptId": self.trace["id"], **previous}

    def abandon(self, error):
        if self.item.terminal:
            return
        from .mini_connected_application import MiniConnectedPublicationUncertain

        uncertain = isinstance(error, MiniConnectedPublicationUncertain) or self.mount.root_sha256 != self.previous_root
        committed = True if self.proved_selected else None if uncertain else False
        disposition = "selected" if committed is True else "unknown" if committed is None else "not-selected"
        self.inbox.finish(self.item, error={"code": getattr(error, "code", -32800 if isinstance(error, InterruptedError) else -32000),
            "message": str(error), "data": {"packetConsumed": committed, "packetCommitted": committed,
                **({"packetSha256": self.binding["packetSha256"]} if self.binding is not None else {}),
                "effectDisposition": disposition, "automaticRetryAllowed": False, "workerRestarted": False}})


def take_suspended_visual_frame(worker, brain, inbox, step, notify_ready, *, resume=None):
    """Take one explicitly neural session's already-admitted packet, in original queue order."""
    from .mini_connected_live_visual import admitted_mini_recorder
    from .mini_connected_metal_acceleration import _ROUTING_FORWARD

    owner = getattr(brain, "_mini_connected_visual_owner", None)
    if (owner is None or brain.device.type != "cpu" or _ROUTING_FORWARD.get() is not None
            or type(step) is not int or not 0 <= step < (1 << 53)
            or getattr(inbox, _FRAME_FIELD, None) is not None or inbox.owner[0] != brain.brain_id):
        return None
    if resume is not None and (step <= resume[1]["sampledTokens"]
            or mini_connected_resumed_capture_owner(worker, brain, inbox.owner[1], inbox.owner[2]) is not resume[0]
            or resume[2] is not None and not any(row.get("observationId") == resume[2]
                for row in brain.decoder.last_generation_sensory_observations)):
        return None
    with worker._observation_lock:
        capture = owner.session
        if capture is None or capture.retired.is_set() or capture.retention != "neural" or owner.snapshot_burst is not None:
            return None
        profile = _capture_profile(capture)
        if profile is None:
            return None
        recorded = None if profile == "visual" else admitted_mini_recorder(owner)
        # Mixed keeps both approved local tracks. Do not silently turn it into
        # a camera-only path if the same microphone has no managed witness.
        if profile != "visual" and recorded is None:
            return None
    with inbox.lock:
        if inbox.closed or not inbox.current():
            return None
        # The Main quote and the consumed packet must share the first ready
        # codec identity; another previously seen binary cannot take its place.
        if not notify_ready(capture, profile, recorded) or not inbox.pending:
            return None
        # Never reorder the queue or take another capture's request.
        item = inbox.pending[0]
        if item.operation != "observe_packet" or item.session_id != capture.session_id:
            return None
        frame = _SuspendedNeuralFrame(worker, brain, inbox, item, owner, capture, step, profile, recorded, resume)
        setattr(inbox, _FRAME_FIELD, frame)
        inbox.pending.popleft()
        return frame
