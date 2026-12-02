"""Explicit no-load observations and exact supported native turn suspension.

Control-reader methods only inspect metadata or set flags. All learned-state
writes and releases stay on the worker's existing serial neural dispatcher.
"""
from __future__ import annotations

import copy
from contextlib import nullcontext
import os
import re
from types import SimpleNamespace

from omni_core.execution_checkpoint import ExecutionCheckpointStore
from omni_core.chat_tool_observation import ChatToolObservationInbox


def _effect_free_companion_resuspension(entry, manifest):
    """Only an already-validated, plain text capsule with no old host effects."""
    if (entry.get("status") != "suspended" or manifest.get("status") != "suspended"
            or manifest.get("phase") != "single-pass"):
        return False
    frontier, presentation, worker = (manifest.get(key) for key in ("frontier", "presentation", "worker"))
    if (type(frontier) is not dict or frontier.get("phase") != "native-text-token-boundary"
            or frontier.get("exactSupportedResume") is not True or type(presentation) is not dict
            or presentation.get("actions") != [] or type(worker) is not dict or worker.get("actions") != []):
        return False
    receipt, inbox = presentation.get("inputReceipt"), worker.get("inbox")
    if (type(receipt) is not dict or receipt.get("nativeAudioInput") is not None or type(inbox) is not dict
            or inbox.get("format") != "omni-chat-observation-frontier" or inbox.get("version") != 2
            or not all(key in worker and inbox.get(key) == worker[key] for key in ("brainId", "turnId"))
            or any(inbox.get(key) != empty for key, empty in (
                ("expected", {}), ("seen", []), ("awaiting", []), ("pending", []), ("receipts", {})))):
        return False
    proof = entry.get("ultraNativeResume", {})
    return type(proof) is dict and all(proof.get(key, []) == [] for key in (
        "actionAliases", "effectOutbox", "imaginationChoices", "imaginationIntents"))


class RootOwnedObservationInbox:
    """Root permission receipts enter only their exact borrowed native inbox."""
    def __init__(self, inbox, execution):
        self.inbox, self.execution = inbox, execution

    def offer(self, value, allocation=None):
        inward = self.execution.inward_observation(value)
        receipt = self.inbox.offer(inward, allocation)
        return {**receipt, "brainId": self.execution.root.brain_id, "turnId": self.execution.root_turn_id,
            "observationId": value["observationId"]}

    def close(self):
        self.inbox.close()

    def wake(self):
        self.inbox.wake()

    def settle_without_result(self, root_action_id):
        if type(root_action_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", root_action_id):
            raise ValueError("invalid terminal action correlation")
        source = self.execution.source_actions.get(root_action_id)
        aliases = getattr(self.execution, "aliases", None)
        if source is not None and source.get("bestWorkDeferredResult") is True and aliases is not None:
            alias = aliases.get(source["actionId"])
            if alias is None or (alias["rootBrainId"], alias["rootTurnId"], alias["rootExecutionId"]) != (
                    self.execution.root.brain_id, self.execution.root_turn_id, self.execution.entry["id"]):
                return False  # A current-root decline cannot settle another root's selected Spawn.
        return source is not None and self.inbox.settle_without_result(source["actionId"])


class WorkerLifecycle:
    def reviewed_execution_runtime_config(self, brain, raw, *, store=None):
        """Resource edits may not change a preserved turn's learned policy."""
        if not isinstance(raw, dict):
            raise ValueError("reviewed runtime settings must be an object")
        if getattr(brain, "_mini_native_host", None) is not None:
            from omni_core.mini_projection_preferences import mini_cpu_runtime_config
            raw = mini_cpu_runtime_config(raw, keep_default_cpu=brain.config.device_resource_settings is None)
        store = store or ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy)
        current = store.current()
        from omni_core.connected_execution import connected_execution_status
        inherited = connected_execution_status(brain)
        suspended = current is not None and current["status"] == "suspended"
        minimum = max(int(brain.current_context.get("tokenCount", 0)), inherited["minimumContextTokens"],
            int(current["minimumContextTokens"]) if suspended else 0)
        requested = raw.get("contextWindowTokens", brain.config.max_seq_len)
        if type(requested) is not int or requested < minimum:
            raise ValueError("runtime context cannot be lower than a retained native execution frontier")
        if suspended or inherited["rootMutationHeld"]:
            from omni_core.runtime_load_config import REVIEWED_RUNTIME_KEYS
            return {key: value for key, value in raw.items() if key in REVIEWED_RUNTIME_KEYS}
        return raw

    def _execution_store(self, params, *, brain=None):
        identifier = self._brain_id(params)
        storage = self._storage(params, identifier)
        if brain is not None and brain.storage_path != storage:
            raise ValueError("native continuation storage owner differs")
        return ExecutionCheckpointStore(storage / "engine", identifier,
            policy=getattr(brain, "resource_policy", None) or self._stdio_resource_policy())

    def instance_status(self, params, request_id=None):
        del request_id
        identifier = self._brain_id(params)
        brain = self.brains.get(identifier)
        from omni_core.mini_connected_adoption import has_mini_connected_stage
        storage = self._storage(params, identifier)
        if has_mini_connected_stage(storage):
            return self._connected_mini_instance_status(identifier, storage, brain)
        store = self._execution_store(params, brain=brain)
        current = store.current()
        suspended = current if current is not None and current["status"] == "suspended" else None
        minimum = max(0, int(brain.current_context.get("tokenCount", 0))) if brain is not None else 0
        if suspended is not None:
            minimum = max(minimum, suspended["minimumContextTokens"])
        status = {"brainId": identifier, "learnedRuntimeResident": brain is not None,
            "minimumContextTokens": minimum, "reconnect": []}
        from omni_core.connected_execution import connected_execution_status
        if brain is not None:
            inherited = connected_execution_status(brain)
        else:
            metadata = store._read(store.engine / "brain.json")
            inherited = connected_execution_status(SimpleNamespace(connected_executions=metadata.get("connected_executions")))
            recent = metadata.get("recent_token_context", [])
            context_count = (metadata.get("current_context") or {}).get("tokenCount", 0)
            if not isinstance(recent, list) or type(context_count) is not int or context_count < 0:
                raise ValueError("saved working-context occupancy is invalid")
            minimum = max(minimum, len(recent), context_count)
            status["minimumContextTokens"] = minimum
        if inherited["entries"]:
            status["inheritedExecutions"] = inherited
            minimum = max(minimum, inherited["minimumContextTokens"])
            status["minimumContextTokens"] = minimum
            pending_entry = next((entry for entry in inherited["entries"] if entry["status"] in {"queued", "suspended"}), None)
            if pending_entry is not None:
                from omni_core.connected_execution import resolve_execution_engine, validated_connected_executions
                metadata = store._read(store.engine / "brain.json")
                owned = next(entry for entry in validated_connected_executions(metadata.get("connected_executions"))["entries"] if entry["id"] == pending_entry["id"])
                source = resolve_execution_engine(store.engine, owned, resumed=bool(owned.get("resumeEnginePath")))
                source_store = ExecutionCheckpointStore(source, owned["parentId"], policy=store.policy)
                manifest = source_store.current(owned.get("resumeCheckpointId", owned["sourceCheckpointId"]))
                try:
                    source_store.require_supported_frontier(manifest)
                    status["resumeCompatibility"] = {"compatible": True}
                except (ValueError, RuntimeError, OSError) as error:
                    status["resumeCompatibility"] = {"compatible": False, "reason": str(error)}
        if suspended is not None:
            status.update(resume=copy.deepcopy(suspended["frontier"]), presentation=copy.deepcopy(suspended["presentation"]))
            try:
                store.require_supported_frontier(suspended)
                status["resumeCompatibility"] = {"compatible": True}
            except (ValueError, RuntimeError, OSError) as error:
                status["resumeCompatibility"] = {"compatible": False, "reason": str(error)}
            else:
                if (getattr(brain, "_mini_native_host", None) is not None and self.worker_role == "neural"
                        and getattr(brain, "_mini_primary_kv_owner", None) is None and not inherited["rootMutationHeld"]):
                    from omni_core.mini_solo_resume_acceleration import solo_mini_resume_manifest_eligible
                    if solo_mini_resume_manifest_eligible(suspended):
                        status["soloMiniProjectionResume"] = True  # Metadata only, not a device or speed receipt.
        with self._steering_lock:
            sessions = [session for (brain_id, _), session in self._chat_steering.items() if brain_id == identifier]
            if sessions:
                minimum = max(minimum, *(session.minimum_context_tokens for session in sessions))
                status["minimumContextTokens"] = minimum
            if any(session.suspension_requested.is_set() for session in sessions):
                status["waitingFor"] = {"kind": "native-boundary", "label": "Waiting for the next supported native text token checkpoint"}
        return status

    def _connected_mini_instance_status(self, identifier, storage, brain):
        """Read the selected format-9 context, without loading any learned owners."""
        from contextlib import closing
        import json
        import sqlite3

        from omni_core.mini_connected_application import _validate_root
        from omni_core.mini_connected_application_state import _assert_database_role, _process_image
        from omni_core.mini_connected_controller_state import capture_mini_connected_controller_state
        from omni_core.mini_connected_execution_selection import FIELD, read_mini_connected_execution_manifest
        from omni_core.mini_connected_sources import _record
        from omni_core.mini_creation_origin import _owned_file
        from omni_core.ultra_whole_brain_catalog import _owned_fd
        from omni_core.unlearning_fence import require_snapshot_source_fence

        mount = getattr(brain, "_mini_connected_mount", None)
        if brain is not None and (mount is None or brain.storage_path != storage):
            raise ValueError("Connected Mini status needs its exact selected storage owner")
        policy = self._stdio_resource_policy() if mount is None else brain.resource_policy
        engine, minimum, suspension = storage / "engine", 0, None
        with _record(engine, "brain.json", policy) as (root, digest):
            _validate_root(root, identifier)
            require_snapshot_source_fence(identifier, root, engine)
            if mount is not None and not mount.retiring:
                mount.require_owner()
                if digest != mount.root_sha256 or root != mount.checkpoint.selected_root:
                    raise ValueError("Connected Mini status found another selected Root")
                minimum = max(len(brain.recent_token_context), int(brain.current_context.get("tokenCount", 0)))
            elif "applicationState" in root:
                image = root["applicationState"]["conversation"]
                relative = image["path"]
                path = _owned_file(engine, relative)
                with _owned_fd(engine, relative, image["bytes"]), policy.reserve_ram(2 * 1024 * 1024, "Connected Mini status SQLite cache"):
                    _process_image(engine, "conversation", image, policy, None)
                    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                        db.execute("PRAGMA query_only=ON")
                        db.execute("PRAGMA trusted_schema=OFF")
                        db.execute("PRAGMA cache_size=-256")
                        _assert_database_role(db, "conversation", identifier)
                        selected = capture_mini_connected_controller_state(db, identifier, policy, image["bytes"])
                if selected is not None:
                    _, capacity, _, tokens, _, text = selected.row
                    context = json.loads(text)
                    if type(context) is not dict or type(context.get("tokenCount")) is not int or not 0 <= context["tokenCount"] <= capacity:
                        raise ValueError("Connected Mini status found invalid selected context occupancy")
                    minimum = max(len(tokens) // 2, context["tokenCount"])
            if FIELD in root:
                manifest = read_mini_connected_execution_manifest(engine, root, policy)
                minimum = max(minimum, manifest["minimumContextTokens"])
                try:
                    ExecutionCheckpointStore(engine, identifier, policy=policy).require_supported_frontier(manifest)
                    compatibility = {"compatible": True}
                except (ValueError, RuntimeError, OSError) as error:
                    compatibility = {"compatible": False, "reason": str(error)}
                suspension = {"resume": copy.deepcopy(manifest["frontier"]), "presentation": copy.deepcopy(manifest["presentation"]),
                    "resumeCompatibility": compatibility}
                if mount is not None and not mount.retiring and self.worker_role == "neural" and compatibility["compatible"]:
                    from omni_core.mini_connected_cached_acceleration import connected_mini_resume_manifest_eligible
                    if connected_mini_resume_manifest_eligible(manifest):
                        suspension["connectedMiniProjectionResume"] = True
                del manifest
        with self._steering_lock:
            minimum = max((minimum, *(session.minimum_context_tokens for (brain_id, _), session
                                      in self._chat_steering.items() if brain_id == identifier)))
        return {"brainId": identifier, "learnedRuntimeResident": brain is not None,
                "minimumContextTokens": minimum, "reconnect": [], "connectedMini": {
                    "formatVersion": 9, "architectureSha256": root["architectureSha256"], "selectedRootSha256": digest},
                **(suspension or {}), **({"resumeCompatibility": {"compatible": False,
                    "reason": "Unload the retired Connected Mini owner before reopening the selected checkpoint."}}
                   if mount is not None and mount.retiring else {})}

    def inherited_execution_presentation(self, params, request_id=None):
        del request_id
        from omni_core.connected_execution import _digest, resolve_execution_engine, validated_connected_executions
        identifier = self._brain_id(params)
        root_store = self._execution_store(params, brain=self.brains.get(identifier))
        metadata = root_store._read(root_store.engine / "brain.json")
        entries = validated_connected_executions(metadata.get("connected_executions"))["entries"]
        entry = next((value for value in entries if value["id"] == params.get("executionId")), None)
        if entry is None:
            raise ValueError("The inherited turn is not owned by this instance")
        source = resolve_execution_engine(root_store.engine, entry, resumed=bool(entry.get("resumeEnginePath")))
        store = ExecutionCheckpointStore(source, entry["parentId"], policy=root_store.policy)
        manifest = store.current(entry.get("resumeCheckpointId", entry["sourceCheckpointId"]))
        digest = _digest(manifest)
        if (digest != entry.get("resumeManifestSha256", entry["sourceManifestSha256"])
                or manifest["bindingId"] != entry["sourceBindingId"]):
            raise ValueError("The inherited published frontier lost its exact source binding")
        return {"brainId": identifier, "executionId": entry["id"], "parentId": entry["parentId"],
            "originalTurnId": entry["originalTurnId"], "rootHumanMessageId": entry["rootHumanMessageId"],
            "frontier": {**copy.deepcopy(manifest["frontier"]), "turnId": entry["rootTurnId"]},
            "presentation": copy.deepcopy(manifest["presentation"]),
            **({"companionResuspensionSha256": digest} if _effect_free_companion_resuspension(entry, manifest) else {})}

    def request_chat_suspension(self, params):
        identifier, turn_id = self._brain_id(params), params.get("streamId")
        if not isinstance(turn_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", turn_id):
            raise ValueError("invalid native suspension turn identity")
        with self._steering_lock:
            session = self._chat_steering.get((identifier, turn_id))
            if session is None or not session.generation_open:
                return {"requested": False}
            session.suspension_requested.set()
        return {"requested": True, "waitingFor": {"kind": "native-boundary",
            "label": "Waiting for a supported native text token boundary; Unload is not Stop"}}

    def suspend_instance(self, params, request_id=None):
        identifier = self._brain_id(params)
        brain = self.brains.get(identifier)
        from omni_core.mini_connected_adoption import has_mini_connected_stage
        storage = self._storage(params, identifier)
        connected_mini = has_mini_connected_stage(storage)
        if "miniFactorInstallSelection" in params and (connected_mini or "expectedMiniSelectedRootSha256" in params):
            raise ValueError("Solo Mini factor suspension cannot borrow a connected Mini boundary")
        connected_selections = {"miniConnectedNapInstallSelection", "miniConnectedFactorInstallSelection"} & params.keys()
        if connected_selections:
            if not connected_mini:
                raise ValueError("Connected Mini suspension cannot borrow another architecture")
            if len(connected_selections) != 1:
                raise ValueError("Connected Mini retirement requires exactly one installation selection")
            return self._suspend_mini_connected_nap_without_save(params, identifier, storage, brain, request_id, key=next(iter(connected_selections)))
        if "expectedMiniSelectedRootSha256" in params:
            from omni_core.mini_connected_layout import is_mini_connected_digest
            expected = params["expectedMiniSelectedRootSha256"]
            if (not connected_mini or not is_mini_connected_digest(expected) or brain is not None
                    or identifier in self._mini_connected_retirements or identifier in self._brain_leases
                    or params.get("nativeEvolutionBoundary") is not None
                    or params.get("pendingObservations", []) != [] or params.get("pendingInheritedObservations", []) != []):
                raise ValueError("Cold Connected Mini suspension requires its exact saved Root without a live owner")
            status = self.instance_status(params)
            if (status["learnedRuntimeResident"] or status.get("connectedMini", {}).get("selectedRootSha256") != expected
                    or status.get("resume", {}).get("checkpointId") != params.get("expectedCheckpointId")):
                raise ValueError("Cold Connected Mini suspension no longer sees its exact selected Root")
            return {**status, "unloaded": True}
        store = None if connected_mini else self._execution_store(params, brain=brain)
        current = store.current(params.get("expectedCheckpointId")) if store is not None else None
        with self._steering_lock:
            if any(owner == identifier for owner, _ in self._chat_steering):
                return {**self.instance_status(params), "unloaded": False,
                    "waitingFor": {"kind": "native-boundary", "label": "The active native turn has not released its checkpoint boundary"}}
        with self._inline_lock:
            if any(record.brain_id == identifier and getattr(record, "blocks_writer", lambda: True)()
                   for record in self._inline_generations.values()):
                return {**self.instance_status(params), "unloaded": False,
                    "waitingFor": {"kind": "external-effect", "label": "An owned imagination artifact must finish or be claimed before unloading"}}
        with self._observation_lock:
            if any(session.brain_id == identifier for session in self._observation_sessions.values()):
                return {**self.instance_status(params), "unloaded": False,
                    "waitingFor": {"kind": "external-effect", "label": "Disconnect the live sensory session before unloading; reconnect explicitly after Load"}}
        if connected_mini:
            pending = params.get("pendingObservations", [])
            if (params.get("nativeEvolutionBoundary") is not None or not isinstance(pending, list)
                    or params.get("pendingInheritedObservations", []) != []):
                raise ValueError("Connected Mini Unload cannot consume another native continuation")
            selected = self.instance_status(params).get("resume", {}).get("checkpointId")
            if selected != params.get("expectedCheckpointId"):
                raise ValueError("Connected Mini Unload needs the exact retained cursor without replacing it")
            if pending:
                if selected is None or brain is None:
                    raise ValueError("Connected Mini has no warm retained turn for its late tool results; nothing was discarded")
                from omni_core.mini_connected_execution_selection import update_mini_connected_suspended_worker
                manifest = self._execution_store(params, brain=brain).current(selected)
                update_mini_connected_suspended_worker(self, brain, manifest,
                    self._merge_suspended_observations(manifest["worker"], pending, brain), request_id, method="suspend_instance")
            if brain is not None or identifier in self._mini_connected_retirements:
                self.unload(params, None)  # Does not select uncommitted scratch or discard pending delivery.
            return {**self.instance_status(params), "unloaded": True}
        if "miniFactorInstallSelection" in params:
            return self._suspend_mini_factor_without_save(params, identifier, brain, store, current, request_id)
        replacement = params.get("nativeEvolutionBoundary")
        replacement_ack = None
        if replacement is not None:
            from omni_core.ultra_native_evolution import validate_suspend_boundary
            replacement = validate_suspend_boundary(brain, replacement, current)
        pending = params.get("pendingObservations", [])
        if not isinstance(pending, list):
            raise ValueError("pending suspended observations must be a list")
        if current is not None and current["status"] == "suspended" and pending:
            worker = self._merge_suspended_observations(current["worker"], pending, brain)
            current = store.update_worker(current["checkpointId"], worker)
        elif pending:
            raise ValueError("pending observations have no owned suspended turn")
        inherited_pending = params.get("pendingInheritedObservations", [])
        if not isinstance(inherited_pending, list):
            raise ValueError("inherited suspended observations must be a list")
        if inherited_pending:
            if brain is None:
                raise ValueError("late inherited effects must be durably staged before native unload acknowledgement")
            from omni_core.connected_execution import stage_inherited_observations
            for entry in inherited_pending:
                if not isinstance(entry, dict) or set(entry) != {"executionId", "observations"} or not isinstance(entry["observations"], list):
                    raise ValueError("inherited suspended evidence has invalid ownership")
                stage_inherited_observations(brain, entry["executionId"], entry["observations"])
        if brain is not None:
            if current is None or current["status"] != "suspended":
                clock = brain._owned_activity_clock()
                previously_paused = clock.paused
                clock.pause()
                try:
                    brain.save()
                except BaseException:
                    if not previously_paused:
                        clock.resume()
                    raise
            if replacement is not None:
                from omni_core.ultra_native_evolution import saved_suspend_boundary
                replacement_ack = saved_suspend_boundary(brain, replacement)
            cancel_samples = getattr(self, "cancel_native_mcp_for_brain", None)
            if callable(cancel_samples): cancel_samples(identifier, "instance-unloaded")
            brain.close()
            self.brains.pop(identifier, None)
        store.mark_unloaded()
        self._release_owner_lease(identifier)
        output_leases = getattr(self, "_spontaneous_output_leases", None)
        temporary_media = output_leases.discard_brain(identifier) if output_leases is not None else {"complete": True, "preservedUnverifiedJobIds": []}
        return {**self.instance_status(params), "unloaded": True, "temporaryMediaCleanup": temporary_media,
            **({"nativeEvolutionBoundary": replacement_ack} if replacement_ack is not None else {})}

    def _require_connected_mini_nap_quiet(self, identifier):
        with self._steering_lock, self._inline_lock, self._observation_lock:
            if (any(owner == identifier for owner, _ in self._chat_steering)
                    or any(record.brain_id == identifier and getattr(record, "blocks_writer", lambda: True)()
                           for record in self._inline_generations.values())
                    or any(owner == identifier for owner, _ in self._native_imagination_jobs)
                    or any(session.brain_id == identifier for session in self._observation_sessions.values())):
                raise PermissionError("Connected Mini Nap cannot discard a live chat, artifact or sensory owner")
        with self._mcp_sampling_lock:
            self._require_connected_mini_nap_no_sampling(identifier)
        if any(owner == identifier for owner, _ in self._spontaneous_output_leases._leases):
            raise PermissionError("Connected Mini Nap cannot discard an owned temporary media result")

    def _require_connected_mini_nap_no_sampling(self, identifier):
        if any(record.brain_id == identifier and record.state in {"queued", "running"} for record in self._mcp_sampling_records.values()):
            raise PermissionError("Connected Mini Nap cannot discard an active native sampling owner")

    def _suspend_mini_connected_nap_without_save(self, params, identifier, storage, brain, request_id, *, key="miniConnectedNapInstallSelection"):
        from omni_core.mini_connected_nap_installation import require_mini_connected_nap_release
        from omni_core.mini_connected_sources import _record

        mount = getattr(brain, "_mini_connected_mount", None)
        if (set(params) - {"brainId", "storagePath", "expectedCheckpointId", "pendingObservations",
                            "pendingInheritedObservations", key}
                or type(params.get("storagePath")) is not str or not params["storagePath"] or identifier.startswith("sidechat-")
                or mount is None or mount.retiring or mount.checkpoint is None or brain.storage_path != storage
                or "connectedExecution" in mount.checkpoint.selected_root or params.get("expectedCheckpointId") is not None
                or params.get("pendingObservations", []) != [] or params.get("pendingInheritedObservations", []) != []):
            raise ValueError("Connected Mini Nap release needs only its original quiet warm owner and selected installation")
        lease = self._brain_leases.get(identifier)
        self._require_pending_idle_output_settled(params)
        self._require_connected_mini_nap_quiet(identifier)
        cancelled = self._request_cancel_check(request_id)
        factor = key == "miniConnectedFactorInstallSelection"
        value = params[key]
        prefix = "omni-mini-connected-factor" if factor else "omni-mini-connected-nap"
        if type(value) is not dict or value.get("format") != prefix + "-install-selection":
            raise ValueError("Connected Mini cannot borrow a different installation family for retirement")
        selected = require_mini_connected_nap_release(brain, lease, value, cancelled=cancelled)
        before = selected["before"]
        self._require_connected_mini_nap_quiet(identifier)
        with self._mcp_sampling_lock:
            self._require_connected_mini_nap_no_sampling(identifier)
            if self.brains.get(identifier) is not brain or self._brain_leases.get(identifier) is not lease:
                raise RuntimeError("Connected Mini Nap release lost its original runtime and OS lease")
            lease.assert_exclusive()
            if cancelled():
                raise InterruptedError("Connected Mini Nap stopped before retiring its unchanged runtime")
            # This existing v9 Unload closes the exact private scratch and
            # pager owners without publishing a Root or a continuation.
            retired = self.unload({"brainId": identifier, "storagePath": str(storage)}, None)
        if (retired.get("unloaded") is not True or lease.held or identifier in self._brain_leases or identifier in self.brains
                or identifier in self._mini_connected_retirements or mount.retirements or mount.checkpoint is not None
                or mount.application_stores is not None):
            raise RuntimeError("Connected Mini Nap release retained part of its original native runtime")
        with os.scandir(storage / "engine") as entries:
            if any(entry.name.startswith(".mini-connected-live-") for entry in entries):
                raise RuntimeError("Connected Mini Nap release found an unsettled native scratch owner")
        with _record(storage / "engine", "brain.json", self._stdio_resource_policy()) as (root, digest):
            if digest != before["rootSha256"] or "connectedExecution" in root:
                raise RuntimeError("Connected Mini Nap release did not preserve its exact before Root")
        status = self.instance_status(params)
        if (status["learnedRuntimeResident"] or "resume" in status
                or status.get("connectedMini", {}).get("selectedRootSha256") != before["rootSha256"]):
            raise RuntimeError("Connected Mini Nap release did not settle its original quiet Root")
        return {**status, "unloaded": True, "temporaryMediaCleanup": {"complete": True, "preservedUnverifiedJobIds": []},
            ("miniConnectedFactorBoundary" if factor else "miniConnectedNapBoundary"): {"format": prefix + "-suspension-boundary", "version": 1, "brainId": identifier,
                "candidateId": selected["candidateId"], "operationId": selected["operationId"], "selectionSha256": selected["selectionSha256"],
                "beforeRootSha256": before["rootSha256"], "beforeParameterSha256": before["parameterSha256"], "workerPid": os.getpid(),
                "leaseReleased": True, "learnedRuntimeResident": False}}

    def _suspend_mini_factor_without_save(self, params, identifier, brain, store, current, request_id):
        from omni_core.mini_factor_installation import require_mini_factor_release
        from omni_core.mini_creation_origin import _owned_file
        from omni_core.persistence import _file_sha256

        if (set(params) - {"brainId", "storagePath", "expectedCheckpointId", "pendingObservations",
                            "pendingInheritedObservations", "miniFactorInstallSelection"}
                or brain is None or current is not None and current.get("status") == "suspended"
                or params.get("expectedCheckpointId") is not None or params.get("pendingObservations", []) != []
                or params.get("pendingInheritedObservations", []) != []):
            raise ValueError("Mini factor release needs only its exact quiet loaded owner and selected installation")
        lease = self._brain_leases.get(identifier)
        self._require_pending_idle_output_settled(params)
        outputs = self._spontaneous_output_leases

        def pending_boundary():
            if any(record.brain_id == identifier and record.state in {"queued", "running"} for record in self._mcp_sampling_records.values()):
                raise ValueError("Mini factor release cannot discard an active native sampling owner")
            if any(owner == identifier for owner, _ in outputs._leases):
                raise ValueError("Mini factor release cannot discard an owned temporary media result")

        with self._mcp_sampling_lock:
            pending_boundary()
        selected = require_mini_factor_release(brain, lease, params["miniFactorInstallSelection"],
            cancelled=self._request_cancel_check(request_id))
        if self.brains.get(identifier) is not brain or self._brain_leases.get(identifier) is not lease:
            raise RuntimeError("Mini factor release lost its exact original runtime owner")
        # Close consumes only derived owners. No Save, cursor update or Root
        # replacement is performed at this boundary, even for a lost ACK.
        with self._mcp_sampling_lock:
            pending_boundary()
            brain.close()
            if self.brains.get(identifier) is not brain:
                raise RuntimeError("Mini factor release lost its actual close acknowledgement")
            del self.brains[identifier]
        try:
            lease.assert_exclusive()
            store.mark_unloaded()
            if _file_sha256(_owned_file(store.engine, "brain.json")) != selected["before"]["rootSha256"]:
                raise RuntimeError("Mini factor release did not preserve its exact saved Root; no install was authorized")
        finally:
            self._release_owner_lease(identifier)
        if lease.held or identifier in self._brain_leases:
            raise RuntimeError("Mini factor release retained its original runtime lease")
        status = self.instance_status(params)
        if status["learnedRuntimeResident"] or "resume" in status:
            raise RuntimeError("Mini factor release did not settle its original quiet runtime")
        before = selected["before"]
        return {**status, "unloaded": True, "temporaryMediaCleanup": {"complete": True, "preservedUnverifiedJobIds": []},
            "miniFactorBoundary": {"format": "omni-mini-factor-suspension-boundary", "version": 1, "brainId": identifier,
                "candidateId": selected["candidateId"], "operationId": selected["operationId"], "selectionSha256": selected["selectionSha256"],
                "beforeRootSha256": before["rootSha256"], "beforeStateChecksum": before["stateChecksum"],
                "beforeParameterChecksum": before["parameterChecksum"], "workerPid": os.getpid(),
                "leaseReleased": True, "learnedRuntimeResident": False}}

    @staticmethod
    def _merge_suspended_observations(worker_state, pending, brain, *, settled_without_result=()):
        policy = getattr(brain, "resource_policy", None)
        reserve = getattr(policy, "reserve_ram", None)
        inbox = ChatToolObservationInbox.from_suspension_state(worker_state["inbox"],
            worker_state["brainId"], worker_state["turnId"],
            lambda size: policy is None or not policy.status(estimated_ram_bytes=size).get("memoryPressure"), reserve_parse=reserve)
        try:
            for observation in pending:
                if not inbox.offer(observation).get("accepted"):
                    raise ValueError("suspended observation could not be admitted; original checkpoint retained")
            for action_id in settled_without_result:
                if not inbox.settle_without_result(action_id):
                    raise ValueError("refused action lost its exact retained wait owner")
            return {**worker_state, "inbox": inbox.suspension_state()}
        finally:
            inbox.close()

    def resume_chat(self, params, request_id=None):
        from worker import RpcFault
        from omni_core.best_work_boundary import best_work_deferred_request_flags
        try:
            deferred_spawn_enabled, deferred_start_enabled = best_work_deferred_request_flags(params)
        except ValueError as error:
            raise RpcFault(-32602, str(error)) from error
        self._require_pending_idle_output_settled(params)
        if any(key in params for key in ("input", "text", "message")):
            raise RpcFault(-32602, "Resume uses the owned checkpoint, never a new input-bearing chat")
        identifier = self._brain_id(params)
        brain = self.brains.get(identifier)
        if brain is None:
            raise RpcFault(-32004, "Explicit Load is required before continuing a saved turn")
        mini_mount = getattr(brain, "_mini_connected_mount", None)
        from omni_core.chat_saved_origin_refusal import saved_origin_refusal_attempt
        attempt = saved_origin_refusal_attempt(self, brain, params, request_id)
        try:
            store = self._execution_store(params, brain=brain)
            checkpoint_id = params.get("checkpointId")
            if not isinstance(checkpoint_id, str) or not re.fullmatch(r"[a-f0-9]{32}", checkpoint_id):
                raise RpcFault(-32602, "Resume requires its exact native checkpoint identity")
            if attempt is not None: attempt.bind_store(store)
            saved = store.current(checkpoint_id)
            # Only this Main-correlated pre-decode prefix may qualify a
            # refusal. Historical materialization, restore and _chat are
            # OUTSIDE it and can never emit its settled-cleanup witness.
            if attempt is not None: store.require_supported_frontier(saved)
        except BaseException as error:
            refusal = None if attempt is None else attempt.refusal(error)
            if refusal is not None:
                raise RpcFault(-32026, "Saved execution was refused before source restoration or finalization.",
                    {"chatOutputSavedOriginRefusal": refusal}) from error
            if attempt is not None and (attempt.reserve_unresolved or attempt.leases): error.retirement_owner = attempt
            raise
        finally:
            if attempt is not None and not attempt.finish_prefix():
                # An uncertain own reservation remains pinned and cannot be
                # called a settled refusal or silently replaced by a Load.
                pass
        turn_id = saved["frontier"]["turnId"]
        if params.get("streamId", turn_id) != turn_id:
            raise RpcFault(-32602, "Resume stream differs from the saved native turn")
        completed = next((receipt for receipt in brain.completed_chat_turns if receipt.get("turnId") == turn_id
            and receipt.get("inputSha256") == saved["frontier"]["inputSha256"]), None)
        if completed is not None:
            result = brain._completed_chat_result(completed)
            store.finish(saved["checkpointId"], turn_id=turn_id)
            return result
        if saved["status"] != "suspended":
            raise RpcFault(-32602, "The saved native turn is not suspended")
        pending = params.get("pendingObservations", [])
        if not isinstance(pending, list):
            raise RpcFault(-32602, "pendingObservations must be a list")
        original_manifest_sha256 = None
        if mini_mount is not None and not pending and params.get("pendingNoResultActions", []) == []:
            from omni_core.mini_connected_execution_selection import require_mini_connected_execution_selection
            original_manifest_sha256 = require_mini_connected_execution_selection(mini_mount.checkpoint.selected_root)["manifestSha256"]
        def select_worker_state(value, state):
            if mini_mount is None:
                return store.update_worker(value["checkpointId"], state)
            from omni_core.mini_connected_execution_selection import update_mini_connected_suspended_worker
            return update_mini_connected_suspended_worker(self, brain, value, state, request_id)
        if pending:
            saved = select_worker_state(saved, self._merge_suspended_observations(saved["worker"], pending, brain))
        from omni_core.best_work_boundary import best_work_deferred_action_enabled, pending_best_work_deferred_action
        deferred = pending_best_work_deferred_action(saved["worker"])
        if deferred is not None:
            settlements = params.get("pendingNoResultActions", [])
            if (not isinstance(settlements, list) or any(type(action_id) is not str
                    or re.fullmatch(r"[a-f0-9]{32}", action_id) is None for action_id in settlements)):
                raise RpcFault(-32602, "pending action completions require exact ids on a saved chat")
            if deferred not in settlements:
                # A host retry/restart has no authority to send a second copy
                # of the proposal. Hold the original durable speech frontier
                # until its actual outcome (or exact no-result) is admitted.
                action = next(action for action in saved["worker"]["actions"] if action.get("actionId") == deferred)
                if not best_work_deferred_action_enabled(action, spawn=deferred_spawn_enabled, start=deferred_start_enabled,
                        connected_mini_spawn=mini_mount is not None):
                    raise RpcFault(-32602, "This saved Best Work handoff still awaits its selected action outcome")
                return {"brainId": identifier, "turnId": turn_id, "inputSha256": saved["frontier"]["inputSha256"],
                    "suspended": True, "turnCommitted": False, "resume": saved["frontier"], "bestWorkEffectActionId": deferred,
                    **({"connectedMiniPauseRootSha256": mini_mount.root_sha256} if mini_mount is not None else {})}
            saved = select_worker_state(saved, self._merge_suspended_observations(saved["worker"], (), brain,
                settled_without_result=(deferred,)))
        cpu_resume_projection = connected_resume_append = solo_resume_append = None
        restore_options = {}
        if mini_mount is not None and self.worker_role == "neural" and request_id:
            from omni_core.acceleration import acceleration_enabled
            if acceleration_enabled():
                def prepare_connected_resume(selected):
                    nonlocal cpu_resume_projection, connected_resume_append
                    with self._active_request_lock:
                        if self._active_request != ("resume_chat", str(request_id)):
                            return
                    if (selected != saved or self.brains.get(identifier) is not brain or mini_mount.retiring
                            or getattr(brain, "_mini_connected_mount", None) is not mini_mount
                            or mini_mount.checkpoint.decoder is not brain.decoder
                            or mini_mount.request.plan.policy is not brain.resource_policy):
                        return
                    from omni_core.mini_connected_cpu_acceleration import prepare_mini_connected_cpu_resume

                    cancelled = self._request_cancel_check(request_id)
                    try:
                        if (not pending and params.get("pendingNoResultActions", []) == []
                                and not deferred_spawn_enabled and not deferred_start_enabled):
                            from omni_core.mini_connected_cached_acceleration import prepare_mini_connected_cached_resume
                            connected_resume_append = prepare_mini_connected_cached_resume(brain, selected, cancelled=cancelled)
                        if connected_resume_append is None:
                            cpu_resume_projection = prepare_mini_connected_cpu_resume(brain.decoder,
                                brain.resource_policy, cancelled=cancelled)
                    except InterruptedError as error:
                        if cancelled() and getattr(error, "retirement_owner", None) is None:
                            from worker import ChatGenerationCancelled
                            raise ChatGenerationCancelled("Connected Mini Resume stopped before restoring its cursor") from error
                        raise
                restore_options["_prepare_connected_mini_resume"] = prepare_connected_resume
        elif (getattr(brain, "_mini_native_host", None) is not None and self.worker_role == "neural" and request_id
                and not pending and params.get("pendingNoResultActions", []) == []
                and not deferred_spawn_enabled and not deferred_start_enabled):
            from omni_core.acceleration import acceleration_enabled
            if acceleration_enabled():
                def prepare_solo_resume(selected):
                    nonlocal solo_resume_append
                    with self._active_request_lock:
                        if self._active_request != ("resume_chat", str(request_id)):
                            return
                    if selected != saved or self.brains.get(identifier) is not brain:
                        return
                    from omni_core.mini_solo_resume_acceleration import prepare_mini_solo_resume_append

                    solo_resume_append = prepare_mini_solo_resume_append(brain, selected,
                        cancelled=self._request_cancel_check(request_id))
                restore_options["_prepare_solo_mini_resume_append"] = prepare_solo_resume
        manifest, payload, reader = store.restore(brain, saved["checkpointId"], **restore_options)
        from worker import ChatSteeringState
        key = (identifier, turn_id)
        session = ChatSteeringState(identifier, turn_id, request_id=str(request_id or ""), claimed=True)
        with self._steering_lock:
            reserved = self._chat_steering.get(key)
            if reserved is not None:
                if reserved.claimed or reserved.request_id != str(request_id or ""):
                    from omni_core.chat_finalization import NativeChatFinalizationCursor
                    cursor = payload.get("cursor")
                    if type(cursor) is NativeChatFinalizationCursor: cursor.close()
                    reader.close(); payload["context"]["before_parameters"].close()
                    raise RpcFault(-32602, "The retained turn already has an active worker owner")
                session = reserved
                session.claimed = True
            self._chat_steering[key] = session
        try:
            if mini_mount is not None:
                from omni_core.mini_connected_execution_selection import FIELD, own_mini_connected_resumed_turn
                try:
                    with own_mini_connected_resumed_turn(self, brain, manifest, session, request_id,
                            payload=payload, original_manifest_sha256=original_manifest_sha256) as retained:
                        from omni_core.generation_cursor import NativeGenerationCursor
                        cursor = payload.get("cursor")
                        append_scope = nullcontext()
                        if connected_resume_append is not None:
                            from omni_core.mini_connected_cached_acceleration import own_mini_connected_cached_resume
                            append_scope = own_mini_connected_cached_resume(connected_resume_append, retained, manifest, payload, reader)
                        with (cpu_resume_projection.execution(brain.decoder, reader) if cpu_resume_projection is not None
                                and type(cursor) is NativeGenerationCursor and any(item is cursor for item in reader._owners)
                                else nullcontext()), append_scope:
                            result = self._chat({**params, "streamId": turn_id}, request_id, session.requested.is_set,
                                resume_payload=payload, resume_manifest=manifest)
                        selected = mini_mount.checkpoint.selected_root.get(FIELD)
                        if result.get("suspended"):
                            observed = result.get("resume", {}).get("checkpointId")
                            if selected is None or selected["checkpointId"] != observed or observed == manifest["checkpointId"]:
                                raise RuntimeError("Connected Mini did not select its actual replacement cursor")
                        elif selected is not None or result.get("turnCommitted") is not True:
                            raise RuntimeError("Connected Mini resumed turn has no observed terminal Root")
                        return result
                except BaseException:
                    # A failed decode may already have changed in-memory
                    # state. Cold re-open only the actually selected Root.
                    mini_mount.retiring = True
                    raise
            from omni_core.mini_live_resume_boundary import own_mini_resume_boundary
            with own_mini_resume_boundary(self, brain, request_id, manifest, payload) as mini_capture:
                append_scope = nullcontext()
                if solo_resume_append is not None:
                    from omni_core.mini_solo_resume_acceleration import own_mini_solo_resume_append
                    append_scope = own_mini_solo_resume_append(solo_resume_append, brain, mini_capture, session,
                        manifest, payload, reader)
                with append_scope:
                    result = self._chat({**params, "streamId": turn_id}, request_id, session.requested.is_set,
                        resume_payload=payload, resume_manifest=manifest)
                if not result.get("suspended"):
                    store.finish(mini_capture.checkpoint_id if mini_capture is not None else manifest["checkpointId"], turn_id=turn_id)
                return result
        finally:
            from omni_core.chat_finalization import NativeChatFinalizationCursor, retained_restored_finalization
            retained = retained_restored_finalization(brain, payload, reader)
            if retained is None:
                cursor = payload.get("cursor")
                if type(cursor) is NativeChatFinalizationCursor: cursor.close()
                reader.close()
                payload["context"]["before_parameters"].close()
            close_samples = getattr(self, "close_native_mcp_turn", None)
            if callable(close_samples): close_samples(identifier, turn_id)
            with self._steering_lock:
                if session.observation_inbox is not None:
                    session.observation_inbox.close()
                self._chat_steering.pop(key, None)

    def resume_inherited_chat(self, params, request_id=None):
        """Continue an adopted frontier via its registered regional owners."""
        self._require_pending_idle_output_settled(params)
        from worker import ChatSteeringState, RpcFault
        from omni_core.connected_execution import ConnectedExecutionQueue, _digest
        if any(key in params for key in ("input", "text", "message")):
            raise RpcFault(-32602, "Inherited resume never admits another input")
        root = self._get(params)
        execution_id = params.get("executionId")
        if not isinstance(execution_id, str) or not re.fullmatch(r"[a-f0-9]{64}", execution_id):
            raise RpcFault(-32602, "Inherited resume requires its owned execution identity")
        companion_digest = params.get("companionResuspensionSha256")
        if companion_digest is not None:
            if (type(companion_digest) is not str or not re.fullmatch(r"[a-f0-9]{64}", companion_digest)
                    or self.inherited_execution_presentation(params).get("companionResuspensionSha256") != companion_digest):
                raise RpcFault(-32602, "The companion's reviewed inherited checkpoint changed; review it again")
        with ConnectedExecutionQueue(root).prepare(execution_id) as execution:
            if companion_digest is not None and (not hasattr(execution, "manifest")
                    or not _effect_free_companion_resuspension(execution.entry, execution.manifest)
                    or _digest(execution.manifest) != companion_digest):
                raise RpcFault(-32602, "The companion's reviewed inherited checkpoint changed before opening")
            if not hasattr(execution, "payload"):
                return execution.run()
            turn_id = execution.root_turn_id
            if params.get("streamId", turn_id) != turn_id:
                raise RpcFault(-32602, "Inherited resume stream has another root turn owner")
            key = (root.brain_id, turn_id)
            session = ChatSteeringState(root.brain_id, turn_id, request_id=str(request_id or ""), claimed=True)
            with self._steering_lock:
                reserved = self._chat_steering.get(key)
                if reserved is not None:
                    if reserved.claimed or reserved.request_id != str(request_id or ""):
                        raise RpcFault(-32602, "The inherited frontier already has an active writer")
                    session = reserved; session.claimed = True
                self._chat_steering[key] = session
            try:
                if getattr(execution.brain.config, "hardware_tier", None) == "ultra-workstation":
                    from omni_core.ultra_connected_execution import UltraInheritedExecutionSession
                    if type(execution) is not UltraInheritedExecutionSession:
                        raise ValueError("native inherited dispatch requires its exact retained session owner")
                    with execution.invocation():
                        return self._chat({**params, "streamId": turn_id}, request_id, session.requested.is_set,
                            resume_payload=execution.payload, resume_manifest=execution.manifest, execution_session=execution)
                return self._chat({**params, "streamId": turn_id}, request_id, session.requested.is_set,
                    resume_payload=execution.payload, resume_manifest=execution.manifest, execution_session=execution)
            finally:
                close_samples = getattr(self, "close_native_mcp_turn", None)
                if callable(close_samples): close_samples(root.brain_id, turn_id)
                with self._steering_lock:
                    if session.observation_inbox is not None: session.observation_inbox.close()
                    self._chat_steering.pop(key, None)

    def stop_inherited_chat(self, params, request_id=None):
        del request_id
        from omni_core.connected_execution import ConnectedExecutionQueue, stop_unloaded_connected_execution
        identifier = self._brain_id(params)
        root = self.brains.get(identifier)
        with self._steering_lock:
            if any(owner == identifier for owner, _ in self._chat_steering):
                raise ValueError("An active inherited turn must reach its live Stop boundary first")
        if root is not None:
            return ConnectedExecutionQueue(root).stop(params.get("executionId"))
        storage = self._storage(params, identifier)
        _lease, acquired = self._owner_lease(identifier, storage)
        try:
            policy = self._stdio_resource_policy()
            path = storage / "engine" / "brain.json"
            from omni_core.ultra_state_store import _safe_ancestors, _regular, _json
            _safe_ancestors(path.parent)
            info = path.lstat(); _regular(info)
            with policy.reserve_ram(info.st_size * 40 + 65536, "unloaded inherited Stop exact saved RCC metadata"):
                raw = path.read_bytes()
                saved = _json(raw, 128)
                after = path.lstat()
                if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
                        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise ValueError("unloaded inherited Stop saved allocation changed during its bounded read")
                config = saved.get("config") or {}
                if config.get("hardware_tier") == "ultra-workstation":
                    from omni_core.ultra_complete_state import validate_parent
                    from omni_core.offload import ResourcePolicy
                    validate_parent(saved, identifier)
                    policy = ResourcePolicy(storage,
                        ram_reserve_bytes=config.get("ram_reserve_bytes", 0), disk_reserve_bytes=config.get("disk_reserve_bytes", 0),
                        system_ram_share_percent=config.get("system_ram_share_percent", 0),
                        storage_bytes_per_second=config.get("storage_bytes_per_second", 0), hardware_tier="ultra-workstation",
                        include_accelerator_memory=False, shared_resource_owner_id=identifier,
                        shared_storage_pool_bytes=config.get("storage_pool_bytes", 0),
                        device_resource_settings=config.get("device_resource_settings"))
                # The typed native publisher reopens/owns its own source
                # metadata under this same saved allocation; no uncharged
                # second decoded tree survives the protocol-read window.
                del config, saved, raw
            return stop_unloaded_connected_execution(storage, identifier, params.get("executionId"), policy)
        finally:
            if acquired: self._release_owner_lease(identifier)

    def stop_suspended_chat(self, params, request_id=None):
        del request_id
        identifier = self._brain_id(params)
        _lease, acquired = self._owner_lease(identifier, self._storage(params, identifier))
        try:
            return self._stop_suspended_chat_owned(params)
        finally:
            if acquired: self._release_owner_lease(identifier)

    def _stop_suspended_chat_owned(self, params):
        identifier = self._brain_id(params)
        brain = self.brains.get(identifier)
        store = self._execution_store(params, brain=brain)
        checkpoint_id = params.get("checkpointId")
        if not isinstance(checkpoint_id, str) or not re.fullmatch(r"[a-f0-9]{32}", checkpoint_id):
            raise ValueError("Stop requires its exact suspended native checkpoint identity")
        turn_id = params.get("turnId")
        with self._steering_lock:
            if (identifier, turn_id) in self._chat_steering:
                raise ValueError("Stop on an active turn must use its live generation control")
        from omni_core.mini_connected_adoption import has_mini_connected_stage
        storage = self._storage(params, identifier)
        if has_mini_connected_stage(storage):
            from omni_core.mini_connected_execution_selection import stop_mini_connected_execution
            root_sha = stop_mini_connected_execution(storage, self._brain_leases.get(identifier), store.policy,
                checkpoint_id, turn_id, brain=brain)
            return {"stopped": True, "brainId": identifier, "turnId": turn_id, "checkpointId": checkpoint_id,
                "inputReceiptRetained": True, "selectedRootSha256": root_sha}
        value = store.current(checkpoint_id)
        store.finish(value["checkpointId"], turn_id=turn_id, stopped=True)
        return {"stopped": True, "brainId": self._brain_id(params), "turnId": turn_id,
            "checkpointId": value["checkpointId"], "inputReceiptRetained": True}
