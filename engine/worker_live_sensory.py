"""Capture controls queue metadata; only the real reply owner encodes packets."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import threading
from pathlib import Path

from live_sensory_queue import LIVE_SENSORY_CONTROL, LiveSensoryInbox, capture_permission_hash, weight_inspection_session


class LiveSensoryIntegrationFailed(RuntimeError):
    """An actual owner must recover; an unknown partial effect is not retryable."""


class WorkerLiveSensory:
    def cancel_weight_inspection_control(self, params):
        if type(params) is not dict or set(params) != {"brainId", "streamId", "requestId"}:
            raise ValueError("Weight inspection Stop requires its exact owner and request")
        with self._live_sensory_lock:
            inbox = self._live_sensory.get((params["brainId"], params["streamId"]))
        if inbox is None or not inbox.current():
            raise ValueError("Weight inspection Stop has no current originating turn")
        inbox.retire_session(weight_inspection_session(params["requestId"]), "weight-inspection-stopped")
        return {"cancellationRequested": True, "requestId": params["requestId"]}

    def _native_weight_inspection_result(self, payload, inbox, brain, session_id):
        from omni_core.weight_space import inspect_weights
        allowed = {"brainId", "storagePath", "target", "component", "offset", "count", "baseParameterChecksum"}
        if (set(payload) - allowed or payload.get("brainId") != brain.brain_id
                or not isinstance(payload.get("storagePath"), str)
                or Path(payload["storagePath"]).resolve() != brain.storage_path.resolve()):
            raise ValueError("Weight inspection has another current native owner")
        result = inspect_weights(brain, target=payload.get("target"), component=payload.get("component", "weight"),
            offset=payload.get("offset", 0), count=payload.get("count", 128),
            base_parameter_checksum=payload.get("baseParameterChecksum"),
            cancelled=lambda: not inbox.current() or inbox.session_retired(session_id))
        if not inbox.current() or inbox.session_retired(session_id):
            raise ValueError("Weight inspection turn or request retired before result delivery")
        return result

    def service_native_weight_inspection(self, brain_id, turn_id):
        """Read on the generation's existing writer, never the stdin reader."""
        with self._live_sensory_lock:
            inbox = self._live_sensory.get((brain_id, turn_id))
        brain = self.brains.get(brain_id)
        if inbox is None or brain is None: return
        while True:
            item = inbox.take_operation("weight_inspect")
            if item is None: break
            try:
                result = self._native_weight_inspection_result(item.payload(), inbox, brain, item.session_id)
                inbox.finish(item, result=result)
            except Exception as error:
                inbox.finish(item, error={"code": -32000, "message": str(error),
                    "data": {"liveBrainModified": False, "automaticRetryAllowed": False}})

    def initialize_live_sensory(self):
        self._live_sensory_lock = threading.RLock()
        self._live_sensory = {}
        self._mini_visual_stop_receipts = {}  # At most one last Stop per live mount, no packet bytes.

    def _live_sensory_current(self, key, session, request_id):
        with self._active_request_lock, self._steering_lock:
            return (self._active_request is not None and self._active_request[1] == request_id
                and self._active_request[0] in {"chat", "resume_chat", "resume_inherited_chat"}
                and self._chat_steering.get(key) is session and session.claimed and session.generation_open
                and not session.requested.is_set() and not session.suspension_requested.is_set()
                and not session.suspension_freezing and not self._cooperative_cancel.is_set())

    @staticmethod
    def _live_session_binding(session):
        return {"brainId": session.brain_id, "captureRevision": session.capture_revision,
            "permissionSha256": capture_permission_hash(session.permission),
            "maxPacketBytes": session.max_packet_bytes, "maxInFlight": session.max_in_flight}

    def open_live_sensory(self, key, request_id):
        with self._steering_lock:
            session = self._chat_steering.get(key)
            if session is None or session.request_id != str(request_id or ""):
                raise ValueError("capture inbox has no exact native request owner")
        inbox = LiveSensoryInbox(key[0], key[1], str(request_id or ""), self._send,
            lambda: self._live_sensory_current(key, session, str(request_id or "")))
        with self._live_sensory_lock:
            if key in self._live_sensory:
                raise ValueError("capture inbox already belongs to this turn")
            self._live_sensory[key] = inbox
        return inbox

    def close_live_sensory(self, key, inbox):
        with self._live_sensory_lock:
            if self._live_sensory.get(key) is inbox:
                self._live_sensory.pop(key, None)
        frame = vars(inbox).pop("_mini_connected_neural_frame", None)
        try:
            snapshot_owner = vars(inbox).pop("_mini_working_snapshot_owner", None)
            if snapshot_owner is not None:
                from omni_core.mini_connected_snapshot_capture import discard_reply_snapshot
                discard_reply_snapshot(self, snapshot_owner, inbox)
            if frame is not None:
                frame.abandon(InterruptedError("capture turn retired before the original neural frame settled"))
        finally:
            inbox.close()

    def retire_mini_connected_visual(self, params, *, cancelled):
        """Retire only the exact registered byte window, never a neural owner."""
        session_id, brain_id = params.get("sessionId"), params.get("brainId")
        if type(session_id) is not str or type(brain_id) is not str:
            return None
        with self._observation_lock:
            session = self._observation_sessions.get(session_id)
            owner = getattr(session, "_mini_connected_visual", None)
            if owner is None:
                previous = self._mini_visual_stop_receipts.get(brain_id)
                if (previous is not None and previous[1]["id"] == session_id and previous[0].storage == params.get("storagePath")
                        and not set(params) - {"brainId", "storagePath", "sessionId", "retireOnly"}):
                    return dict(previous[1])
                return None
            owner.retire(session, params)
            state = "stopping" if params.get("retireOnly") is True else "cancelled" if cancelled else "stopped"
            result = {**self._observation_session_payload(session), "state": state}
            if state != "stopping":
                self._mini_visual_stop_receipts[brain_id] = (owner, result)
            return result

    def live_sensory_control(self, request):
        """Reader lane: owned metadata/bytes only, no brain or neural access."""
        from stdio_request_admission import retain_request_allocation
        params = request.get("params", {})
        key = (params.get("brainId"), params.get("streamId"))
        payload, operation = params.get("payload"), params.get("operation")
        # Quiescent connected capture has no chat inbox. Stop addresses only
        # its actual registered session; never decode or visit neural state
        # from stdin. First latch Stop, then retire once its packet settled.
        if (set(params) == {"brainId", "streamId", "operation", "payload"} and type(payload) is dict
                and operation in {"stop_observation", "cancel_observation"}
                and key == (payload.get("brainId"), payload.get("sessionId"))):
            result = self.retire_mini_connected_visual(payload, cancelled=operation == "cancel_observation")
            if result is not None:
                with self._live_sensory_lock:
                    owner_inboxes = tuple(inbox for (brain_id, _turn), inbox in self._live_sensory.items() if brain_id == key[0])
                for inbox in owner_inboxes:
                    inbox.retire_session(payload["sessionId"])
                return {"jsonrpc": "2.0", "id": request.get("id"), "result": result}
        with self._live_sensory_lock:
            inbox = self._live_sensory.get(key)
        if inbox is None or not inbox.current():
            raise ValueError("live sensory request does not own an active reply")
        if not isinstance(payload, dict):
            raise ValueError("live sensory request has no capture payload")
        session_id = payload.get("sessionId")
        if operation in {"stop_observation", "cancel_observation"}:
            with self._observation_lock:
                session = self._observation_sessions.get(session_id)
                if session is None or session.brain_id != key[0]:
                    raise ValueError("capture retirement has another session owner")
                if getattr(session, "_mini_connected_visual", None) is not None:
                    raise ValueError("Connected Mini visual Stop needs its exact quiescent session identity")
                session.retired.set()
            # Retire before Main waits for any outstanding packet. No pending
            # capture bytes are carried into another turn or resume checkpoint.
            inbox.retire_session(session_id)
            if payload.get("retireOnly") is True:
                result = {**self._observation_session_payload(session), "state": "stopping"}
            else:
                result = self._finish_observation(payload, cancelled=operation == "cancel_observation")
            return {"jsonrpc": "2.0", "id": request.get("id"), "result": result}
        with self._observation_lock:
            session = self._observation_sessions.get(session_id)
            binding = self._live_session_binding(session) if session is not None and not session.retired.is_set() else None
            settings, control = payload.get("settings"), payload.get("control")
            ordinary_snapshot = (binding is not None and getattr(session, "_mini_connected_visual", None) is not None
                and session.retention == "working" and (
                    operation == "resolve_observation_control" and type(control) is dict and control.get("kind") == "snapshot"
                    or operation == "observe_packet" and type(settings) is dict and "observationControlId" in settings))
        allocation = retain_request_allocation(request)
        try:
            inbox.offer(request, allocation, binding, ordinary_snapshot=ordinary_snapshot)
        except BaseException:
            if allocation is not None: allocation.release()
            raise
        # Deliberately deferred. Only an actual integration/failure below sends
        # this RPC response. Queue admission is not a consumed observation.
        return None

    def _defer_mini_resume_ack(self, turn, observation, allocation):
        inbox, item, session = turn.inbox, turn.item, turn.session
        binding = dict(turn.binding)
        size = len(turn.data)
        held, settled = allocation, False

        def finish(*, result=None, error=None):
            nonlocal settled, held
            if settled:
                return
            settled = True
            try:
                try:
                    turn.retire_resume()  # No raw payload after the request allocation returns.
                finally:
                    inbox.finish(item, result=result, error=error)
            finally:
                if held is not None:
                    held.release()
                    held = None

        def disposition(committed, effect):
            return {"packetConsumed": committed, "packetCommitted": committed, "effectDisposition": effect,
                "packetSha256": binding["packetSha256"], "automaticRetryAllowed": False, "workerRestarted": False}

        def deliver():
            nonlocal held
            if settled:
                return
            if not turn.selected:
                raise RuntimeError("uncertified Mini resumed capture cannot acknowledge its packet")
            active = inbox.current()
            if active:
                with inbox.lock:
                    active = not inbox.closed
                    if active:
                        inbox.retain_binding(held)
                        held = None
            with self._observation_lock:
                active = (active and self._observation_sessions.get(item.session_id) is session
                    and not session.retired.is_set() and session.capture_revision == binding["captureRevision"]
                    and capture_permission_hash(session.permission) == turn.receipt["permissionSha256"]
                    and binding["sequence"] > session.last_sequence and turn.receipt["timestampMs"] >= session.last_timestamp_ms)
                if active:
                    session.last_sequence, session.last_timestamp_ms = binding["sequence"], turn.receipt["timestampMs"]
                    session.packets_accepted += 1
                    session.bytes_accepted += size
                    session_payload = self._observation_session_payload(session)
            if active:
                finish(result={"session": session_payload, "observation": observation,
                    "actions": [], "sensoryBinding": binding})
            else:
                finish(error={"code": -32800, "message": "capture stopped after its Mini cursor and packet were selected",
                    "data": disposition(True, "selected")})

        def abandon(error):
            if settled:
                return
            if turn.admitted:
                turn.brain._native_execution_restore_required = True
            fate = getattr(error, "mini_live_packet_root_fate", None)
            if turn.selected:
                committed, effect = True, "selected"
            elif fate in ("old", "not-attempted"):
                committed, effect = False, "not-selected"
            else:
                committed, effect = None, "unknown"
            finish(error={"code": getattr(error, "code", -32800 if isinstance(error, InterruptedError) else -32000),
                "message": str(error), "data": disposition(committed, effect)})

        turn.resume_boundary.defer(turn, deliver, abandon)

    def _drain_connected_working_capture(self, inbox, item, brain, payload, step, *, ordinary_snapshot=False):
        from omni_core.mini_connected_live_visual import observe_mini_connected_visual
        from omni_core.mini_connected_working_capture import issue_active_working_capture

        with self._observation_lock:
            session = self._observation_sessions.get(item.session_id)
            owner = getattr(session, "_mini_connected_visual", None)
        if owner is None or not ordinary_snapshot and item.operation != "observe_packet":
            raise ValueError("Connected Mini requires an already registered working-only capture during ordinary Chat")
        scope = issue_active_working_capture(self, brain, inbox, item, session, step, ordinary_snapshot=ordinary_snapshot)
        if ordinary_snapshot and item.operation == "resolve_observation_control":
            from omni_core.mini_connected_snapshot_capture import settle_mini_connected_snapshot
            return settle_mini_connected_snapshot(self, brain, session, owner, payload,
                cancelled=lambda: not inbox.current(), active_scope=scope)
        observation, proof = observe_mini_connected_visual(self, brain, session, owner, payload,
            self._decode_observation_packet, cancelled=lambda: not inbox.current(), active_scope=scope)
        with self._observation_lock:
            if self._observation_sessions.get(item.session_id) is not session or session.retired.is_set():
                raise InterruptedError("Connected Mini working capture retired before its acknowledgement")
            session.last_sequence, session.last_timestamp_ms = observation["sequence"], observation["timestampMs"]
            session.packets_accepted += 1
            session.bytes_accepted += observation["packetBytes"]
            return {"session": self._observation_session_payload(session), "observation": observation,
                "actions": [], "connectedMiniCapture": proof}

    def service_ordinary_working_snapshot(self, inbox, brain, step):
        """Service one reserved packet on the actual ordinary boundary, without a reply cue."""
        item = inbox.take_ordinary_snapshot()
        if item is None:
            return
        try:
            result = self._drain_connected_working_capture(inbox, item, brain, item.payload(), step, ordinary_snapshot=True)
        except Exception as error:
            inbox.finish(item, error={"code": getattr(error, "code", -32800 if isinstance(error, InterruptedError) else -32000),
                "message": str(error), "data": {"automaticRetryAllowed": False}})
        else:
            inbox.finish(item, result=result)

    def drain_live_sensory(self, inbox, brain, authority_brain, current, step, episode_id):
        from omni_core.whole_path_scheduler import world_effect_barrier
        bindings, refined = [], current
        with world_effect_barrier():
            while True:
                item = inbox.take()
                if item is None: break
                integration_started = False
                binding_allocation = None
                mini_turn = None
                already_selected_type = ()
                try:
                    payload = item.payload()
                    if not isinstance(payload.get("storagePath"), str) or Path(payload["storagePath"]).resolve() != authority_brain.storage_path.resolve():
                        raise ValueError("live capture storage has another native owner")
                    if not inbox.current():
                        raise ValueError("live capture turn retired before integration")
                    if getattr(authority_brain, "_mini_connected_mount", None) is not None and item.operation != "weight_inspect":
                        if brain is not authority_brain:
                            raise ValueError("Connected Mini capture cannot borrow an inherited or private brain")
                        observation = self._drain_connected_working_capture(inbox, item, brain, payload, step)
                        inbox.finish(item, result=observation)
                        # Real capture recurrence, but no reply bias, sensory
                        # binding or value that can escape into a Pause cursor.
                        if payload.get("modality") == "audio":
                            break  # At most one owned codec window per actual decoder boundary.
                        continue
                    if item.operation == "weight_inspect":
                        result = self._native_weight_inspection_result(payload, inbox, authority_brain, item.session_id)
                    elif item.operation == "start_observation":
                        result = self.start_observation(payload, None)
                    elif item.operation == "resolve_observation_control":
                        integration_started = True  # records owned operational evidence
                        result = self.resolve_observation_control(payload, None, persist=False)
                    else:
                        with self._observation_lock:
                            session = self._observation_sessions.get(item.session_id)
                            if session is None or session.retired.is_set():
                                raise ValueError("capture session retired before integration")
                            binding = self._live_session_binding(session)
                            if payload.get("captureRevision") != binding["captureRevision"] or payload.get("permissionSha256") != binding["permissionSha256"]:
                                raise ValueError("capture revision or permission changed before integration")
                        modality, mime, data, settings, sequence, timestamp = self._decode_observation_packet(session, payload)
                        if payload.get("videoRuntime") is not None:
                            self.configure_video_runtime(payload["videoRuntime"], None)
                        if hashlib.sha256(data).hexdigest() != payload.get("packetSha256"):
                            raise ValueError("live capture byte checksum changed")
                        if not inbox.current() or session.retired.is_set():
                            raise ValueError("capture retired before neural admission")
                        # Pending proof can grow while a real Ponder/search
                        # runs. Charge its metadata before any neural effects;
                        # the ordinary packet allocation is still held too.
                        binding_allocation = brain.resource_policy.reserve_ram(
                            8192 + 8 * sum(len(str(value)) for value in (*inbox.owner, item.session_id, episode_id)),
                            "live sensory binding provenance")
                        scope = nullcontext()
                        if session.retention == "neural" and brain.__dict__.get("_mini_native_host") is not None:
                            from omni_core.mini_active_live_learning import (MiniLivePacketAlreadySelected,
                                mini_live_turn_scope, prepare_mini_live_turn_packet)
                            if brain is not authority_brain:
                                raise ValueError("borrowed regions cannot retain a solo Mini live packet")
                            already_selected_type = MiniLivePacketAlreadySelected
                            mini_turn = prepare_mini_live_turn_packet(self, inbox, brain, item, session, payload,
                                data, modality, episode_id, step)
                            scope = mini_live_turn_scope(mini_turn)
                        integration_started = mini_turn is None
                        from omni_core.ultra_app_activity import native_activity_call
                        with scope:
                            observation, refined = native_activity_call(brain, brain.condition_live_packet, refined,
                                modality=modality, mime_type=mime, payload=data, session_id=item.session_id,
                                sequence=sequence, timestamp_ms=timestamp, retention=session.retention,
                                settings=settings, permission_source=session.permission["source"],
                                episode_assembly_id=episode_id,
                                cancelled=lambda: not inbox.current() or session.retired.is_set())
                        if mini_turn is not None and mini_turn.resume_boundary is not None:
                            if mini_turn.resume_root_sha is None or mini_turn.selected:
                                raise RuntimeError("Mini resumed capture lost its staged packet before the cursor boundary")
                            self._defer_mini_resume_ack(mini_turn, observation, binding_allocation)
                            binding_allocation = None
                            bindings.append(dict(mini_turn.binding))
                            break  # Keep other packets queued until the actual cursor is selected.
                        if mini_turn is not None:
                            from omni_core.mini_live_packet_learning import consume_mini_live_packet_ack
                            if not mini_turn.selected:
                                raise RuntimeError("Mini live packet has no selected turn receipt")
                            consume_mini_live_packet_ack(brain, observation)
                        if not inbox.current() or session.retired.is_set():
                            raise RuntimeError("capture retired during native integration")
                        # Updating the metadata after the actual conditioning is
                        # the linearized consume point, never enqueue or decode.
                        with self._observation_lock:
                            session.last_sequence, session.last_timestamp_ms = sequence, timestamp
                            session.packets_accepted += 1; session.bytes_accepted += len(data)
                        if mini_turn is not None:
                            bindings.append(dict(mini_turn.binding))
                        else:
                            source = ["omni-live-sensory-v1", inbox.owner[0], inbox.owner[1], item.session_id,
                                str(sequence), str(payload["captureRevision"]), observation["packetSha256"]]
                            identifier = hashlib.sha256("\0".join(source).encode()).hexdigest()
                            bindings.append({"observationId": identifier, "observationKind": "live-sensory",
                                "sessionId": item.session_id, "sequence": sequence,
                                "captureRevision": payload["captureRevision"], "packetSha256": observation["packetSha256"],
                                "episodeAssemblyId": observation["assemblyId"], "generationStep": int(step)})
                        inbox.retain_binding(binding_allocation)
                        binding_allocation = None
                        result = {"session": self._observation_session_payload(session), "observation": observation,
                            "actions": [], "sensoryBinding": bindings[-1]}
                    inbox.finish(item, result=result)
                except Exception as error:
                    exact_fate = None
                    replay_selected = isinstance(error, already_selected_type)
                    if mini_turn is not None:
                        integration_started = mini_turn.admitted or bool(getattr(brain, "_native_execution_restore_required", False))
                        if mini_turn.resume_boundary is not None:
                            if mini_turn.admitted:
                                brain._native_execution_restore_required = True
                            mini_turn.retire_resume()  # Failed before the Resume boundary took this request.
                        root_fate = getattr(error, "mini_live_packet_root_fate", None)
                        # A physical selection that has not authenticated its
                        # turn receipt is not a positive packet ACK.
                        exact_fate = "selected" if mini_turn.selected else "unknown" if root_fate == "selected" else root_fate
                    if integration_started and brain is not authority_brain:
                        # Fence before callbacks/finally blocks can replace
                        # the raised exception: these regional owners are
                        # borrowed from the actual connected root.
                        authority_brain._connected_recovery_required = True
                    delivery_error = None
                    try:
                        disposition = {"packetConsumed": None if integration_started else False,
                            "effectDisposition": "unknown" if integration_started else "not-started",
                            "automaticRetryAllowed": False, "workerRestarted": False}
                        if replay_selected or exact_fate == "selected":
                            disposition.update(packetConsumed=True, packetCommitted=True,
                                effectDisposition="already-committed" if replay_selected else "selected")
                        elif exact_fate is not None:
                            disposition.update(packetConsumed=None if exact_fate == "unknown" else False,
                                packetCommitted=None if exact_fate == "unknown" else False,
                                effectDisposition="unknown" if exact_fate == "unknown" else "not-selected")
                        inbox.finish(item, error={"code": getattr(error, "code", -32000), "message": str(error),
                            "data": disposition})
                    except Exception as failure:
                        delivery_error = failure
                    finally:
                        if binding_allocation is not None:
                            binding_allocation.release()
                    if integration_started:
                        # Settling may already have touched packed state. Do
                        # not continue and later save it as an unconsumed
                        # packet, or claim an in-memory snapshot rolled it all
                        # back. The existing failed-chat checkpoint recovery
                        # owns this actual turn. Borrowed inherited owners
                        # instead require the explicit shared-root fence.
                        try:
                            inbox.close("capture-integration-effects-unknown")
                        finally:
                            if (mini_turn is not None and isinstance(error, InterruptedError)
                                    and self._cooperative_cancel.is_set() and exact_fate != "unknown"):
                                from omni_core.brain import ChatGenerationCancelled
                                raise ChatGenerationCancelled("chat cancelled at the Mini live capture checkpoint") from error
                            raise LiveSensoryIntegrationFailed(str(error)) from error
                    if delivery_error is not None:
                        raise delivery_error
        return {"memoryBias": refined, "observationBindings": bindings} if bindings else {}
