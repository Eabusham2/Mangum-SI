"""Format-9 capture on the existing leased native graph."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256
from io import BytesIO
import math
import os
import re
import time

import torch
from torch.nn import functional as F

from .mini_connected_learning import _mounted_graph
from .mini_native_modalities import mini_modality_owners
from .parameter_diagnostics import native_parameter_read_only
from .ultra_live_video import UltraLiveVideoWindows
from .ultra_temporal import ObservationStamp, ResourceHooks
from .unlearning_fence import reject_source


_ENCODING = ContextVar("mini_connected_live_visual_encoding", default=None)
_MIMES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
_AUDIO_FORMAT = "omni-mini-connected-live-audio"
_WORKING_FORMAT = "omni-mini-connected-live-working"
_ACTIVE_AUDIO_MIMES = frozenset({"audio/webm", "audio/ogg", "audio/mp4"})
_RECORDER_MILLISECONDS = {"fallback": 1500, "balanced": 1000, "high": 750, "native": 500}
_AUDIO_MIMES = frozenset({"audio/webm", "audio/ogg", "audio/opus", "audio/mp4", "audio/aac",
    "audio/pcm-f32le", "audio/x-pcm-f32le", "audio/pcm-s16le", "audio/x-pcm-s16le", "audio/wav", "audio/x-wav", "audio/wave"})
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_FORMAT = "omni-mini-connected-live-visual"
_KIND = "connected-mini-live-visual"
_OBSERVATION_SOURCE = "live-observation"
_OBSERVATION_IMPORTANCE = .62


def mini_connected_visual_capabilities(brain):
    mount, hosts = _mounted_graph(brain)
    if "connectedExecution" in mount.checkpoint.selected_root:
        raise ValueError("Connected Mini visual capture waits for the saved turn to finish")
    visual, video, audio = True, True, True
    for region, host in zip(brain.decoder.regions, hosts, strict=True):
        config, hub = region.config, host.forest.modalities
        with host.memory.pager._lock:
            owners = mini_modality_owners(hub)
            detail = (hub.vision.projection.owner if config.vision_enabled
                      else hub.image.encoder_projection.owner if config.image_enabled else None)
            motion = hub.video.encoder_projection.owner if config.video_enabled else None
            sound = hub.audio.encoder_projection.owner if config.audio_enabled else None
            visual = visual and detail is not None and detail in owners and detail.revision > 0
            video = video and detail is not None and detail in owners and motion is not None and motion in owners and motion.revision > 0
            audio = (audio and sound is not None and sound in owners and sound.revision > 0
                     and type(config.audio_samples) is int and config.audio_samples >= 4 and config.audio_samples % 4 == 0
                     and config.audio_samples == brain.config.audio_samples)
    return {"imageNeural": visual, "audioNeural": audio, "videoNeural": video}


class _MountedVisualOwner:
    """One transient session/real-frame window, closed with its existing Mount."""

    def __init__(self, worker, brain, mount):
        self.worker, self.brain, self.mount = worker, brain, mount
        self.storage = str(mount.request.storage)
        self.session = self.video = self.busy = None
        self.width = self.height = 0
        self.episodes = {}
        self.snapshot_burst = self.snapshot_fps = None
        self.snapshot_limit, self.snapshot_mode = 0, "auto"
        self.configure_control = self.configure_envelope = None
        self.working_carry, self.working_retirements = None, []
        self.recorder_codecs, self.audio_clip_ms = {}, None

    def close(self):
        # Callers serialize with the original Worker observation lock. The
        # control lane can mark Stop while a frame still owns its RAM pages.
        with self.worker._observation_lock:
            if self.busy is not None:
                raise ValueError("Connected Mini visual capture still has its original packet settling")
            session = self.session
            if session is not None:
                session.retired.set()
            if self.video is not None:
                self.video.close()
                self.video = None
            if self.working_carry is not None or self.working_retirements:
                from .mini_connected_working_capture import close_working_capture
                close_working_capture(self)
            if session is not None and self.worker._observation_sessions.get(session.session_id) is session:
                del self.worker._observation_sessions[session.session_id]
            self.session, self.episodes = None, {}
            self.snapshot_burst = None
            self.configure_control = None
            self.recorder_codecs, self.audio_clip_ms = {}, None

    def close_mount(self):
        with self.worker._observation_lock:
            self.close()
            previous = self.worker._mini_visual_stop_receipts.get(self.brain.brain_id)
            if previous is not None and previous[0] is self:
                del self.worker._mini_visual_stop_receipts[self.brain.brain_id]

    def retire(self, session, params):
        with self.worker._observation_lock:
            if (self.session is not session or self.worker._observation_sessions.get(session.session_id) is not session
                    or params.get("brainId") != session.brain_id or params.get("storagePath") != self.storage
                    or set(params) - {"brainId", "storagePath", "sessionId", "retireOnly"}):
                raise ValueError("Connected Mini visual Stop has another capture owner")
            session.retired.set()
            if params.get("retireOnly") is not True:
                self.close()

    @contextmanager
    def packet(self, session):
        with self.worker._observation_lock:
            if (self.session is not session or session.retired.is_set() or self.busy is not None
                    or self.worker._observation_sessions.get(session.session_id) is not session):
                raise ValueError("Connected Mini visual packet lost its registered session")
            self.busy = session
        try:
            yield
        finally:
            with self.worker._observation_lock:
                self.busy = None


def register_mini_connected_visual(worker, brain, session, capture):
    mount, _ = _mounted_graph(brain)
    with worker._active_request_lock:
        if worker._active_request is not None:
            raise ValueError("Connected Mini visual registration requires its idle loaded writer")
    visual = any(modality != "audio" for modality in session.modalities)
    width, height = (capture.get("width"), capture.get("height")) if visual else (0, 0)
    if (worker is not mount.request.worker or session.retention not in ("working", "neural")
            or not set(session.modalities) <= {"image", "video", "audio"}
            or visual and (any(type(extent) is not int or extent < 1 for extent in (width, height))
                           or width * height > ((1 << 53) - 1) // 24)):
        raise ValueError("Connected Mini requires its original capture and measured visual dimensions where applicable")
    mount.require_checkpoint_authority(worker, brain, "live-capture-registration")
    with brain.resource_policy.reserve_ram(65536 + 24 * width * height, "Connected Mini capture decode envelope"):
        pass
    owner = getattr(brain, "_mini_connected_visual_owner", None)
    if owner is None:
        owner = _MountedVisualOwner(worker, brain, mount)
        mount.retirements.append(owner.close_mount)
        brain._mini_connected_visual_owner = owner
    if (owner.mount is not mount or owner.worker is not worker or owner.session is not None or owner.video is not None
            or owner.working_carry is not None or owner.working_retirements):
        raise ValueError("Connected Mini already owns a visual session; Stop it before opening another")
    previous = worker._mini_visual_stop_receipts.get(brain.brain_id)
    if previous is not None and previous[1]["id"] == session.session_id:
        raise ValueError("Connected Mini requires a fresh capture session after Stop")
    owner.session, owner.width, owner.height = session, width, height
    owner.snapshot_limit = 0
    owner.configure_envelope = None
    benchmark = capture.get("benchmarkClass")
    owner.audio_clip_ms = (_RECORDER_MILLISECONDS.get(benchmark) if "audio" in session.modalities and
        type(benchmark) is str else None)
    if session.modalities == ("video",) and session.permission["source"] in ("camera", "screen"):
        fps, native_fps, mode = capture.get("fps"), capture.get("sourceNativeFps", capture.get("fps", 1)), capture.get("mode", "auto")
        safe_fps = (1 << 53) // 5 - 1
        if (type(native_fps) is int and 1 <= native_fps <= safe_fps and (fps is None or type(fps) is int and 1 <= fps <= native_fps)
                and mode in ("auto", "motion", "balanced", "detail")):
            owner.snapshot_fps, owner.snapshot_mode, owner.snapshot_limit = fps, mode, 5 * native_fps
            if not width % 2 and not height % 2:
                from .mini_connected_capture_configure import configure_envelope
                owner.configure_envelope = configure_envelope(capture, width, height, fps)
    session._mini_connected_visual = owner


def _visual_scope(brain):
    selected = _ENCODING.get()
    if (selected is None or selected[0].brain is not brain or selected[0].busy is not selected[0].session
            or selected[0].mount is not brain._mini_connected_mount):
        raise ValueError("Connected Mini sensory readout requires the exact active native packet")
    return selected


def mini_connected_live_symbol(brain, name):
    _, hosts = _visual_scope(brain)
    return torch.cat([host.memory.space.symbol(name) for host in hosts])


def mini_connected_live_frames(brain):
    owner, _ = _visual_scope(brain)
    if owner.video is None:
        # The stock bounded temporal window retains real encoded frames only
        # in this live session. It never writes raw frame bytes to the Root.
        owner.video = UltraLiveVideoWindows(brain.brain_id + ":mini-visual",
            max_frames=min(region.config.video_frames for region in brain.decoder.regions),
            resources=ResourceHooks(brain.resource_policy.reserve_ram))
    return owner.video


def _require_frame(data, mime, owner):
    from PIL import Image

    try:
        with BytesIO(data) as stream, Image.open(stream) as source:
            if source.format != _MIMES[mime] or source.size != (owner.width, owner.height) or getattr(source, "is_animated", False):
                raise ValueError("live visual frame format or measured capture dimensions changed")
            # A valid header alone cannot append a corrupt frame into a later
            # real temporal window. Preflight the full current image decoding.
            source.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Connected Mini live visual frame could not be completely decoded") from error


def _audio_settings(mime, settings):
    if (mime not in _AUDIO_MIMES or set(settings) - {"sampleRate", "channels", "durationMs"}
            or any(type(value) is not int or not 1 <= value <= (1 << 53) - 1 for value in settings.values())
            or "pcm-" in mime and not {"sampleRate", "channels"} <= settings.keys()):
        raise ValueError("Connected Mini audio needs its original encoded clip or explicitly measured PCM capture")


def admitted_mini_recorder(owner):
    """Quote a codec witnessed under this session's previously consumed clip, never provision one."""
    if os.name not in ("posix", "nt") or owner.audio_clip_ms is None or not owner.recorder_codecs:
        return None
    gateway = owner.worker._codec_gateway
    with gateway.condition:
        selected = gateway.selected_configuration
        if (type(selected) is not dict or selected.get("executablePath") != gateway.selected_path
                or gateway.selected_identity != (gateway.selected_path, selected.get("binarySha256"))
                or any(type(selected.get(key)) is not str or not _SHA.fullmatch(selected[key])
                    for key in ("artifactSha256", "binarySha256"))):
            return None
        mimes = sorted(mime for mime, verified in owner.recorder_codecs.items() if mime in _ACTIVE_AUDIO_MIMES and verified == selected)
        return {"mimeTypes": mimes, "durationMs": owner.audio_clip_ms, "artifactSha256": selected["artifactSha256"],
            "binarySha256": selected["binarySha256"]} if mimes else None


def _observe_audio(brain, data, mime, settings, stopped, *, used_codec=None, max_model_samples=None, active_pipe=False):
    from .native_live_audio import perceive_live_audio

    embedding, measured = perceive_live_audio(brain, data, mime, settings, cancelled=stopped,
        _used_codec=used_codec, _max_model_samples=max_model_samples, _active_pipe=active_pipe)
    window = brain.config.audio_samples
    samples = measured.get("modelSamples")
    if (type(samples) is not int or samples < 1 or measured.get("modelSampleRate") != 16000
            or measured.get("decodedWindows") != (samples + window - 1) // window
            or measured.get("wholeInputTraversed") is not True or measured.get("nativeSensory") is not True
            or measured.get("rawSourceRetained") is not False or measured.get("transcriptUsed") is not False):
        raise RuntimeError("Connected Mini audio produced no exact whole-source native coverage")
    return embedding, {**measured, "windowSize": window, "tailSamples": samples % window}


def _advance_episode(brain, hosts, embedding, episode, fingerprint, modality, check):
    admitted, routed, spikes, assemblies = [], [], [], []
    for index, (region, host, part) in enumerate(zip(brain.decoder.regions, hosts, embedding.split(brain.decoder.widths, -1), strict=True)):
        check()
        signal = region.memory_bridge.transpose_projection(part)[0]
        if not bool(torch.isfinite(signal).all()) or float(signal.norm()) <= 1e-8:
            raise ValueError("Connected Mini original region returned no finite visual cue")
        cue = F.normalize(signal, dim=0)
        past = None if episode is None else episode[1][index]
        if past is not None:
            with host.memory._operation:
                if past not in host.memory.assembly_by_id:
                    raise ValueError("Connected Mini visual episode lost its original regional assembly")
        learned = host.memory.learn_vector(cue, fingerprint=fingerprint, kind=modality + "-perception",
            source=_OBSERVATION_SOURCE, source_label="live microphone capture" if modality == "audio" else "live visual capture",
            importance=_OBSERVATION_IMPORTANCE)
        local = learned["assembly_id"]
        if (past is not None and past != local) or type(local) is not str or not re.fullmatch(r"[a-f0-9]{24}", local):
            raise ValueError("Connected Mini did not retain its exact regional sensory episode")
        idea = torch.tanh(region.memory_bridge(learned["vector"].reshape(1, -1)))
        state, controls = region.liquid(idea, state=region.liquid_state.detach(), elapsed=1.)
        region.liquid_state.copy_(state)
        activity, metrics = region.router.route(idea, steps=max(2, int(round(float(controls["ponder_scale"].mean())))),
            learn=episode is None, threshold_offset=float(controls["threshold_offset"].mean()))
        if not bool(torch.isfinite(activity).all()) or not math.isfinite(metrics["spike_rate"]) or not math.isfinite(learned["novelty"]):
            raise ValueError("Connected Mini sensory episode returned nonfinite original activity")
        region_id = region.identity.region_id
        admitted.append({"regionId": region_id, "sourceParentId": region.identity.parent_id,
            "assembly_id": f"{region_id}/{local}", "novelty": float(learned["novelty"])})
        assemblies.append(local)
        routed.append(activity)
        spikes.append({"regionId": region_id, "spike_rate": float(metrics["spike_rate"])})
    return tuple(admitted), tuple(assemblies), torch.cat(routed, -1), tuple(spikes)


def observe_mini_connected_visual(worker, brain, session, owner, params, decode, *, cancelled, active_scope=None,
                                  _suspended_frame=None):
    from .brain import _iso_now
    from .mini_connected_capture_configure import require_configured_packet
    from .mini_connected_snapshot_capture import snapshot_packet

    mount, hosts = _mounted_graph(brain)
    if active_scope is not None:
        from .mini_connected_working_capture import _ActiveChatCapture
        if (type(active_scope) is not _ActiveChatCapture or active_scope.brain is not brain or active_scope.session is not session
                or active_scope.worker is not worker or active_scope.item.operation != "observe_packet" or active_scope.require() is not mount
                or params.get("modality") not in ("image", "video", "audio")):
            raise ValueError("Connected Mini active capture may only read an original working-only packet")
    if _suspended_frame is not None:
        from .mini_connected_suspended_capture import _SuspendedNeuralFrame

        if (type(_suspended_frame) is not _SuspendedNeuralFrame or active_scope is not None
                or _suspended_frame.owner is not owner or _suspended_frame.capture is not session
                or _suspended_frame.require_frozen() is not mount or params.get("modality") not in ("image", "video", "audio")):
            raise ValueError("Connected Mini neural capture needs its exact suspended media packet")
    if (owner is not getattr(brain, "_mini_connected_visual_owner", None) or owner.mount is not mount
            or owner.worker is not worker or params.get("storagePath") != owner.storage
            or active_scope is None and _suspended_frame is None and "connectedExecution" in mount.checkpoint.selected_root
            or set(params) != {"brainId", "storagePath", "sessionId", "modality", "mimeType", "dataBase64", "packetSha256",
                               "sequence", "timestampMs", "settings", "captureRevision", "permissionSha256"}):
        raise ValueError("Connected Mini packet needs its exact registered, quiescent capture owner")

    audio_deadline = None

    def stopped():
        return cancelled() or session.retired.is_set() or audio_deadline is not None and time.monotonic() >= audio_deadline

    def check():
        if stopped():
            raise InterruptedError("Connected Mini packet stopped before Root selection")
        if active_scope is None:
            brain._check_neural_learning_boundary("Connected Mini live capture")
        else:
            active_scope.require()
            brain.resource_policy.check_active_pressure("Connected Mini private capture during Chat")

    with owner.packet(session):
        require_configured_packet(owner, active_reply=active_scope is not None or _suspended_frame is not None)
        modality, mime, data, settings, sequence, timestamp = decode(session, params)
        content = sha256(data).hexdigest()
        if content != params["packetSha256"] or not _SHA.fullmatch(str(params["permissionSha256"])):
            raise ValueError("Connected Mini live packet byte checksum or permission changed")
        if sequence > (1 << 53) - 1:
            raise ValueError("Connected Mini live packet sequence exceeds its exact identity extent")
        audio = modality == "audio"
        burst = None
        working_only = session.retention == "working"
        recorder_clip = False
        codec, witnessed_codec, max_samples = None, None, None
        pinned_audio, decode_stopped = None, stopped
        if audio:
            _audio_settings(mime, settings)
            recorder_clip = (mime in _ACTIVE_AUDIO_MIMES and owner.audio_clip_ms is not None
                             and settings.get("durationMs") == owner.audio_clip_ms)
            if active_scope is not None or _suspended_frame is not None:
                if os.name not in ("posix", "nt"):
                    raise ValueError("Active encoded microphone clips require a bounded local codec pipe")
                codec = owner.recorder_codecs.get(mime) if recorder_clip else None
                if codec is None:
                    raise ValueError("Receive a complete microphone clip with this session's verified local codec before Chat")
                # A bounded decode/read/conditioning window for an already approved short clip.
                # Refuse the whole packet on overrun; never accept a truncated prefix.
                deadline = time.monotonic() + 2 * owner.audio_clip_ms / 1000.
                if _suspended_frame is None:
                    audio_deadline = deadline  # Preserve the Working-only lifetime.
                else:
                    pinned_audio = _suspended_frame.require_recorder(mime, settings["durationMs"], codec)
                    # The codec deadline bounds only read/reverify/decode. Once
                    # all bytes retire, the existing Root writer owns its own Stop.
                    decode_stopped = lambda: stopped() or time.monotonic() >= deadline
                max_samples = 32 * owner.audio_clip_ms  # Two nominal 16 kHz windows, including recorder jitter.
        elif (modality not in {"image", "video"} or mime not in _MIMES or set(settings) - {"width", "height", "resolutionMode",
                "observationControlId", "burstIndex", "burstCount"}
                or type(settings.get("width")) is not int or type(settings.get("height")) is not int
                or (settings["width"], settings["height"]) != (owner.width, owner.height)
                or "resolutionMode" in settings and settings["resolutionMode"] not in ("native", "current", "custom")):
            raise ValueError("Connected Mini live visual packet changed its original measured capture geometry")
        else:
            burst = snapshot_packet(owner, session, modality, settings, active_scope=active_scope)
            if _suspended_frame is not None and burst is not None:
                raise ValueError("Connected Mini active capture cannot complete a separate Snapshot control")
            if active_scope is not None and active_scope.ordinary_snapshot and burst is None:
                raise ValueError("Connected Mini ordinary snapshot requires its exact requested burst packet")
        media_format = _WORKING_FORMAT if working_only else _AUDIO_FORMAT if audio else _FORMAT
        receipt_id = sha256(f"{media_format}-v1\0{brain.brain_id}\0{session.session_id}\0{sequence}\0{session.capture_revision}".encode()).hexdigest()
        if _suspended_frame is not None:
            mount.require_checkpoint_authority(worker, brain, receipt_id, _suspension=_suspended_frame.suspension)
        elif active_scope is None:
            mount.require_checkpoint_authority(worker, brain, receipt_id)
        else:
            active_scope.require_root()
        def publication_cancelled():
            if stopped():
                return True
            reject_source(brain, hashes=(content,), logical_ids=("trace:" + receipt_id,))
            return False

        if publication_cancelled():
            raise InterruptedError("Connected Mini packet stopped before admission")
        if not working_only and brain.conversation.entry_reference("trace", receipt_id) is not None:
            raise ValueError("Connected Mini live packet sequence was already selected")
        original_root = mount.root_sha256
        check()
        regional_slots = brain.config.working_memory_slots
        budget = 65536 + 8 * len(data) + 24 * regional_slots * brain.config.idea_dim
        if not audio:
            budget += 24 * owner.width * owner.height
        started = False
        selected = False
        frame_appended = False
        retained_working = False
        try:
            with (brain.resource_policy.reserve_ram(budget, "Connected Mini live capture and regional cues"),
                  torch.inference_mode(False), torch.no_grad()):
                if not audio:
                    _require_frame(data, mime, owner)
                check()
                token = _ENCODING.set((owner, hosts))
                try:
                    if audio:
                        gateway = worker._codec_gateway

                        def used_codec(executable):
                            nonlocal witnessed_codec
                            witnessed_codec = gateway.used_verified_capture_configuration(brain_id=brain.brain_id, executable=executable)

                        source = nullcontext()
                        if codec is not None:
                            from codec_gateway import CodecOwner

                            # The real queued media RPC owns its own decoder
                            # scope, never the Chat/Resume codec request. Its
                            # selected verified binary cannot change or provision.
                            media_scope = _suspended_frame if _suspended_frame is not None else active_scope
                            packet_owner = CodecOwner(str(media_scope.item.request_id), brain.brain_id, stream_id=session.session_id)
                            source = gateway.pinned_scope(packet_owner, decode_stopped, codec)
                        with source:
                            embedding, perception = _observe_audio(brain, data, mime, settings, decode_stopped,
                                used_codec=used_codec if recorder_clip else None, max_model_samples=max_samples,
                                active_pipe=codec is not None)
                        if codec is not None and witnessed_codec != codec:
                            raise ValueError("Connected Mini active microphone lost its verified originally used codec")
                    else:
                        stamp = ObservationStamp(session.session_id, sequence, time.time(), timestamp / 1000.) if modality == "video" else None
                        frame_appended = stamp is not None
                        with native_parameter_read_only(), brain.working_attention_pager.activate(stopped):
                            embedding, perception = brain._live_visual_embedding(data, modality, settings,
                                capture_stamp=stamp, capture_media_type=mime)
                finally:
                    _ENCODING.reset(token)
                if tuple(embedding.shape) != (1, brain.config.idea_dim) or not bool(torch.isfinite(embedding).all()):
                    raise ValueError("Connected Mini perception has another native shared idea shape")
                check()
                if working_only:
                    from .mini_connected_working_capture import advance_working_capture
                    carry, spike_rate, novelty = advance_working_capture(brain, owner, session, embedding, sequence,
                        receipt_id, stopped=stopped, active_scope=active_scope)
                    retained_working = True
                    if (active_scope is None and recorder_clip and witnessed_codec is not None and
                            perception["modelSamples"] <= 32 * owner.audio_clip_ms and mime not in owner.recorder_codecs):
                        owner.recorder_codecs[mime] = witnessed_codec
                    burst_fields = {}
                    if burst is not None:
                        burst_fields = {"observationControlId": burst.identifier, "burstIndex": burst.accepted,
                            "burstCount": burst.count, "resolutionMode": "current"}
                        burst.note(receipt_id, content)
                    return {"brainId": brain.brain_id, "sessionId": session.session_id, "sequence": sequence,
                        "timestampMs": timestamp, "modality": modality, "retention": "working", "assemblyId": None,
                        "spikeRate": spike_rate, "novelty": novelty, "memoryAdmission": "working-only",
                        "packetSha256": content, "packetBytes": len(data), "rawPacketStored": False, "datasetCoverageCommitted": False,
                        "sameBrainSharedIdeaSpace": True, "hiddenBehavioralPrompt": False, "perception": perception, **burst_fields}, {
                        "format": media_format, "formatVersion": 1, "receiptId": receipt_id, "packetCommitted": False,
                        "unchangedRootSha256": original_root, "architectureSha256": mount.checkpoint.selected_root["architectureSha256"],
                        "workingCarry": carry, **({"activeChat": {**active_scope.receipt(),
                            **({"verifiedLocalCodecReused": True} if codec is not None else {})}} if active_scope is not None else {})}
                episode = owner.episodes.get(modality)
                fingerprint = "live:" + receipt_id if episode is None else episode[0]
                if _suspended_frame is not None:
                    # No old KV can survive the original regions' neural change.
                    _suspended_frame.retire_inference_cache()
                started = True
                admitted, assemblies, routed, spikes = _advance_episode(brain, hosts, embedding,
                    episode, fingerprint, modality, check)
                regions = [{"regionId": row["regionId"], "assemblyId": row["assembly_id"]} for row in admitted]
                spike_rate = sum(row["spike_rate"] for row in spikes) / len(spikes)
                novelty = sum(row["novelty"] for row in admitted) / len(admitted)
                brain.liquid_state.copy_(torch.cat([region.liquid_state for region in brain.decoder.regions], -1))
                assembly = regions[0]["assemblyId"]
                salience = min(1., max(0., .45 * novelty + .35 * _OBSERVATION_IMPORTANCE + .2 * spike_rate))
                brain._append_replay(routed, importance=_OBSERVATION_IMPORTANCE, replay_priority=salience, assembly_id=assembly)
                brain._append_working_memory(routed, assembly_id=assembly, source="live-" + modality, salience=salience)
                if getattr(brain, "_mini_connected_regional_lifecycles", None):
                    from .mini_connected_lifecycle_runtime import settle_regional_admissions

                    settle_regional_admissions(brain, admitted, {"idea": routed, "spiking": {"regions": spikes}},
                        source=_OBSERVATION_SOURCE, importance=_OBSERVATION_IMPORTANCE, sensory=True,
                        cancelled=publication_cancelled)
                brain.current_context.update(sensorySlots=min(brain.config.working_memory_slots,
                    max(0, int(brain.current_context.get("sensorySlots", 0))) + 1), updatedAt=_iso_now())
                observation = {"brainId": brain.brain_id, "sessionId": session.session_id, "sequence": sequence,
                    "timestampMs": timestamp, "modality": modality, "retention": "neural", "assemblyId": assembly,
                    "spikeRate": spike_rate, "novelty": novelty, "memoryAdmission": "regional-audio-episode" if audio else "regional-visual-episode",
                    "packetSha256": content, "packetBytes": len(data), "rawPacketStored": False, "datasetCoverageCommitted": False,
                    "sameBrainSharedIdeaSpace": True, "hiddenBehavioralPrompt": False, "perception": perception,
                    "resolutionMode": settings.get("resolutionMode"), **({"observationControlId": burst.identifier,
                        "burstIndex": burst.accepted, "burstCount": burst.count} if burst is not None else {})}
                receipt = {"format": media_format, "formatVersion": 1, "captureRevision": session.capture_revision,
                    "permissionSha256": params["permissionSha256"], "regionalAssemblies": regions, "packetSha256": content,
                    "observation": observation}
                if _suspended_frame is not None:
                    receipt["suspendedTurn"] = _suspended_frame.stage_conditioning(observation, routed)
                    if pinned_audio is not None:
                        receipt["pinnedAudio"] = pinned_audio
                trace = {"id": receipt_id, "kind": "connected-mini-live-audio" if audio else _KIND,
                         "created_at": _iso_now(), "attention_epoch": brain._attention_epoch(), "capture": receipt}
                if _suspended_frame is not None:
                    trace["turn_id"] = _suspended_frame.turn_id
                brain.conversation.append("trace", [trace])
                if brain.conversation.payload_by_id("trace", receipt_id, learning=True) != trace:
                    raise RuntimeError("Connected Mini visual receipt was not eligible for the selected conversation image")
                brain.events.append("live-observation", {"id": receipt_id, "sessionId": session.session_id,
                    "modality": modality, "sequence": sequence, "packetSha256": content, "rawPacketStored": False})
                check()
                if _suspended_frame is None:
                    mount.commit_checkpoint(worker, brain, receipt_id, cancelled=publication_cancelled)
                else:
                    if publication_cancelled():
                        raise InterruptedError("Connected Mini packet stopped before suspended Root selection")
                    _suspended_frame.select(trace)
                selected = True
                if (_suspended_frame is None and recorder_clip and witnessed_codec is not None
                        and perception["modelSamples"] <= 32 * owner.audio_clip_ms):
                    # Only a genuinely selected idle Neural packet qualifies
                    # this original microphone for later same-session Chat.
                    owner.recorder_codecs[mime] = witnessed_codec
                if burst is not None:
                    burst.note(receipt_id, content)
                owner.episodes[modality] = (fingerprint, assemblies)
                return observation, {"format": media_format, "formatVersion": 1, "receiptId": receipt_id,
                    "packetCommitted": True, "selectedRootSha256": mount.root_sha256,
                    "architectureSha256": mount.checkpoint.selected_root["architectureSha256"], "regionalAssemblies": regions,
                    **({"pinnedAudio": pinned_audio} if pinned_audio is not None else {})}
        except BaseException as error:
            from .mini_connected_application import MiniConnectedPublicationUncertain

            fate = ("selected" if selected or mount.root_sha256 != original_root else
                    "unknown" if isinstance(error, MiniConnectedPublicationUncertain) else "not-selected")
            error.connected_mini_visual_fate = fate
            if started:
                # Never let a partial regional effect enter a later generic
                # save. The caller owns an explicit Unload/Load recovery.
                mount.retiring = True
            if frame_appended or started or retained_working:
                # An unselected frame must not contribute to a later packet.
                session.retired.set()
                with worker._observation_lock:
                    if owner.video is not None:
                        try:
                            owner.video.close()
                            owner.video = None
                        except BaseException as cleanup:
                            # Leave the exact unclosed owner attached for Stop
                            # or lease retirement; never lose a raw-frame grant.
                            mount.retiring = True
                            cleanup.connected_mini_visual_fate = fate
                            raise cleanup from error
                    if working_only:
                        from .mini_connected_working_capture import close_working_capture
                        close_working_capture(owner)
            raise
