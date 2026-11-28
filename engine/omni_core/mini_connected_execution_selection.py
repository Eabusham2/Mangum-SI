"""Bind one native token frontier to the exact Connected Mini learned/application Root.

This closure proves metadata custody, not that a cursor is runnable. Cursor
restore must still authenticate its diagnostic and tensor files and admit pages.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .mini_connected_layout import is_mini_connected_digest


FIELD = "connectedExecution"
FORMAT = "omni-mini-connected-execution-selection"
_FIELDS = {"format", "version", "checkpointId", "turnId", "manifestSha256", "bytes", "sourceRootSha256"}
_CHECKPOINT_ID = re.compile(r"[a-f0-9]{32}")
_TURN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RESUMED = ContextVar("mini_connected_resumed_execution", default=None)
_RECOVERY_OBSERVATION = ContextVar("mini_connected_resume_recovery_observation", default=None)
_FRONTIERS = {"single-pass": "native-text-token-boundary", "selected-replay": "native-text-token-boundary",
              "private-search": "native-private-search-boundary"}


def require_mini_connected_cursor_type(cursor, phase):
    from .best_work_frontier import NativeSearchCursor
    from .generation_cursor import NativeGenerationCursor

    if type(phase) is not str or phase not in _FRONTIERS or type(cursor) is not (NativeSearchCursor if phase == "private-search" else NativeGenerationCursor):
        raise ValueError("Connected Mini cursor is outside its exact text or private search boundary")
    if phase == "private-search":
        cursor.validate()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def mini_connected_execution_runtime_sha256():
    """Seal the actual joined Mini consumer as well as its LittleBit foundation."""
    from .execution_compatibility import _digest
    from .mini_application_checkpoint import mini_execution_runtime_sha256

    sources = Path(__file__).parent
    connected = {path.name: _digest(path) for path in sources.glob("mini_connected_*.py")}
    if not {"mini_connected_decoder.py", "mini_connected_application.py", "mini_connected_execution_selection.py"} <= connected.keys():
        raise ValueError("Connected Mini execution runtime sources are incomplete")
    return sha256(_canonical({"littleBit": mini_execution_runtime_sha256(), "connected": connected})).hexdigest()


def mini_connected_suspension_clock(manifest):
    """Extract only the exact immutable paused clock, without tensor decode."""
    from .activity_clock import ActivityClock

    payload = manifest.get("payload")
    if type(payload) is not dict or payload.get("kind") != "map" or type(payload.get("entries")) is not list:
        raise ValueError("Connected Mini cursor lost its selected paused activity")
    matches = [item[1] for item in payload["entries"] if type(item) is list and len(item) == 2 and item[0] == "activityClock"]
    if (len(matches) != 1 or type(matches[0]) is not dict or set(matches[0]) != {"kind", "entries"}
            or matches[0]["kind"] != "map" or type(matches[0]["entries"]) is not list):
        raise ValueError("Connected Mini cursor needs one sealed paused activity clock")
    entries = matches[0]["entries"]
    if len(entries) != 4 or any(type(item) is not list or len(item) != 2 or type(item[0]) is not str for item in entries):
        raise ValueError("Connected Mini cursor has invalid paused activity coordinates")
    clock = ActivityClock.from_state(dict(entries))
    if not clock.paused:
        raise ValueError("Connected Mini cursor cannot restore a running activity clock")
    return clock


def mini_connected_execution_source(root):
    """The base is the selected bank/regions/application, excluding its own cursor selector."""
    if (type(root) is not dict or root.get("format") != "omni-mini-connected-engine"
            or not root.get("selectedRegions") or not root.get("applicationState")):
        raise ValueError("Connected Mini execution needs selected learned regions and application state")
    return sha256(_canonical({key: value for key, value in root.items() if key != FIELD})).hexdigest()


def require_mini_connected_execution_selection(root):
    selected = root.get(FIELD)
    if (type(selected) is not dict or set(selected) != _FIELDS or selected["format"] != FORMAT
            or type(selected["version"]) is not int or selected["version"] != 1
            or type(selected["checkpointId"]) is not str or not _CHECKPOINT_ID.fullmatch(selected["checkpointId"])
            or type(selected["turnId"]) is not str or not _TURN_ID.fullmatch(selected["turnId"])
            or not is_mini_connected_digest(selected["manifestSha256"])
            or type(selected["bytes"]) is not int or not 0 < selected["bytes"] <= 2**53 - 1
            or selected["sourceRootSha256"] != mini_connected_execution_source(root)):
        raise ValueError("Connected Mini execution selector is not bound to its exact native source Root")
    return selected


def mini_connected_execution_neural_files(root):
    roles = [root["selectedLinkBank"], *root["applicationState"].values()]
    for region in root["selectedRegions"]:
        roles.extend((region["core"], region["activity"]))
    files = {role["path"]: {"sha256": role["sha256"], "bytes": role["bytes"]} for role in roles}
    if len(files) != len(roles):
        raise ValueError("Connected Mini execution selected the same native file for distinct roles")
    return files


def require_mini_connected_execution_manifest(root, manifest):
    selected = require_mini_connected_execution_selection(root)
    frontier = manifest.get("frontier") if type(manifest) is dict else None
    binding = manifest.get("binding") if type(manifest) is dict else None
    worker = manifest.get("worker") if type(manifest) is dict else None
    minimum = manifest.get("minimumContextTokens") if type(manifest) is dict else None
    phase = manifest.get("phase") if type(manifest) is dict else None
    presentation = manifest.get("presentation") if type(manifest) is dict else None
    if (type(frontier) is not dict or type(binding) is not dict
            or manifest.get("format") != "omni-native-execution-checkpoint" or type(manifest.get("version")) is not int
            or manifest["version"] != 2 or manifest.get("status") != "suspended"
            or manifest.get("backend") != "cpu" or type(minimum) is not int or not 0 <= minimum < 2**53
            or type(phase) is not str or phase not in _FRONTIERS
            or manifest.get("brainId") != root["brain_id"] or manifest.get("checkpointId") != selected["checkpointId"]
            or frontier.get("checkpointId") != selected["checkpointId"] or frontier.get("turnId") != selected["turnId"]
            or frontier.get("phase") != _FRONTIERS[phase] or frontier.get("exactSupportedResume") is not True
            or type(presentation) is not dict or type(presentation.get("input")) is not str
            or type(presentation.get("publishedText")) is not str or type(presentation.get("actions")) is not list
            or phase == "private-search" and (frontier.get("publishedTokens") != 0 or frontier.get("sampledTokens") != 0
                or presentation["publishedText"] != "")
            or not is_mini_connected_digest(frontier.get("inputSha256"))
            or binding.get("brainId") != root["brain_id"] or binding.get("turnId") != selected["turnId"]
            or binding.get("connectedMiniSourceSha256") != selected["sourceRootSha256"]
            or not is_mini_connected_digest(binding.get("connectedMiniRuntimeSha256"))
            or type(binding.get("attentionEpoch")) is not int or not 0 <= binding["attentionEpoch"] < 2**53
            or type(worker) is not dict or worker.get("brainId") != root["brain_id"] or worker.get("turnId") != selected["turnId"]
            or worker.get("publishedText") != presentation["publishedText"] or worker.get("actions") != presentation["actions"]
            or manifest.get("neuralFiles") != mini_connected_execution_neural_files(root)
            or manifest.get("bindingId") != sha256(_canonical(binding)).hexdigest()):
        raise ValueError("Connected Mini cursor metadata lost its selected native turn or learned state")
    raw = _canonical(manifest)
    if len(raw) != selected["bytes"] or sha256(raw).hexdigest() != selected["manifestSha256"]:
        raise ValueError("Connected Mini cursor manifest is not the Root's exact selected bytes")
    if "connectedMiniBestWork" in manifest:
        from .mini_connected_best_work import require_mini_connected_best_work
        require_mini_connected_best_work(manifest["connectedMiniBestWork"])
    mini_connected_suspension_clock(manifest)
    return manifest


def read_mini_connected_execution_manifest(engine, root, policy):
    from .mini_connected_sources import _record

    selected = require_mini_connected_execution_selection(root)
    path = f".execution/{selected['checkpointId']}/m-{selected['manifestSha256']}.json"
    with _record(engine, path, policy) as (manifest, digest):
        if selected["manifestSha256"] != digest:
            raise ValueError("Connected Mini cursor file was replaced or re-encoded")
        return require_mini_connected_execution_manifest(root, manifest)


def select_mini_connected_execution_manifest(engine, root, manifest, policy):
    """Select only an already-written exact checkpoint; the caller publishes Root last."""
    if FIELD in root or type(manifest) is not dict or type(manifest.get("frontier")) is not dict:
        raise ValueError("Connected Mini execution staging already has a selector or lost the actual frontier")
    raw = _canonical(manifest)
    selection = {"format": FORMAT, "version": 1, "checkpointId": manifest.get("checkpointId"),
                 "turnId": manifest["frontier"].get("turnId"), "manifestSha256": sha256(raw).hexdigest(),
                 "bytes": len(raw), "sourceRootSha256": mini_connected_execution_source(root)}
    selected = {**root, FIELD: selection}
    if read_mini_connected_execution_manifest(engine, selected, policy) != manifest:
        raise ValueError("Connected Mini execution staging changed the actual manifest")
    return selected


@dataclass(frozen=True)
class _ResumedTurn:
    brain: object
    worker: object
    mount: object
    session: object
    turn_id: str
    input_sha256: str
    root_sha256: str
    selector: tuple[str, str]
    phase: str
    settled_tools: object = None

    def require(self, brain, turn_id, input_sha256):
        mount = self.mount
        if (brain is not self.brain or mount.retiring or mount is not getattr(brain, "_mini_connected_mount", None)
                or self.worker.brains.get(brain.brain_id) is not brain or mount.root_sha256 != self.root_sha256
                or turn_id != self.turn_id or input_sha256 != self.input_sha256):
            raise ValueError("Connected Mini continuation cannot replace another turn or selected Root")
        mount.require_owner()
        selected = require_mini_connected_execution_selection(mount.checkpoint.selected_root)
        if self.selector != (selected["checkpointId"], selected["manifestSha256"]):
            raise ValueError("Connected Mini continuation lost its original selected cursor")
        with self.worker._steering_lock:
            if self.worker._chat_steering.get((brain.brain_id, self.turn_id)) is not self.session or not self.session.claimed:
                raise ValueError("Connected Mini continuation lost its actual Worker session")
        return self.selector


@contextmanager
def own_mini_connected_resumed_turn(worker, brain, manifest, session, request_id, *, payload=None, original_manifest_sha256=None):
    """Only the actual warm resume request can replace its selected cursor."""
    mount = getattr(brain, "_mini_connected_mount", None)
    if mount is None or _RESUMED.get() is not None or not request_id or session.request_id != str(request_id):
        raise ValueError("Connected Mini continuation needs one exact warm resume request")
    with worker._active_request_lock:
        if worker._active_request != ("resume_chat", str(request_id)):
            raise ValueError("Connected Mini continuation lost its actual dispatch request")
    root = mount.checkpoint.selected_root
    require_mini_connected_execution_manifest(root, manifest)
    selected = root[FIELD]
    frontier = manifest["frontier"]
    with ExitStack() as paid:
        settled = None
        if (original_manifest_sha256 == selected["manifestSha256"] and manifest["phase"] == "single-pass"
                and "trustedBackendExtensionsSha256" not in manifest["binding"] and manifest["worker"].get("actions") and payload is not None):
            from .generation_cursor import NativeGenerationCursor
            from .mini_connected_recovery_tools import certify_settled_read_only_tools
            from .offload import NeuralStateResourcePause
            from .root_metadata_publication import _bound
            from .trusted_backend_extensions import current_backend_fingerprint

            cursor = payload.get("cursor")
            if (type(cursor) is NativeGenerationCursor and current_backend_fingerprint() is None
                    and all(getattr(cursor, field) is None for field in ("resumed_conditioning", "pending_activity", "exact_context_tokens", "exact_context_proof"))):
                worker_state = manifest["worker"]
                try:
                    histories = [cursor.metadata.get(field) for field in ("last_generation_tool_observations",
                        "last_generation_observations", "last_generation_sensory_observations", "last_generation_exact_memory_context")]
                    paid.enter_context(brain.resource_policy.reserve_ram(65536 + 16 * (
                        _bound(worker_state["actions"]) + _bound(worker_state.get("inbox")) + _bound(histories)),
                        "Connected Mini settled utility continuation proof"))
                    settled = certify_settled_read_only_tools(manifest, cursor.metadata, brain.brain_id, frontier["turnId"])
                    if settled is not None and not settled.matches_saved_ledger(worker_state["actions"], payload.get("continuation"), frontier["turnId"]):
                        settled = None
                except (NeuralStateResourcePause, TypeError, ValueError):
                    # Proof is optional; failure to qualify is not a reason to
                    # rerun the original reply or reopen any tool authority.
                    settled = None
        if settled is None:
            paid.close()
        owner = _ResumedTurn(brain, worker, mount, session, frontier["turnId"], frontier["inputSha256"],
            mount.root_sha256, (selected["checkpointId"], selected["manifestSha256"]), manifest["phase"], settled)
        owner.require(brain, frontier["turnId"], frontier["inputSha256"])
        token = _RESUMED.set(owner)
        try:
            yield owner
        finally:
            _RESUMED.reset(token)


def mini_connected_execution_replacement(brain, turn_id, input_sha256):
    if FIELD not in brain._mini_connected_mount.checkpoint.selected_root:
        return None
    owner = _RESUMED.get()
    if owner is None:
        raise ValueError("Connected Mini cannot replace its paused cursor outside the original continuation")
    return owner.require(brain, turn_id, input_sha256)


def mini_connected_resumed_capture_owner(worker, brain, turn_id, request_id):
    """Read only the installed ordinary token-resume capability; no replacement."""
    owner = _RESUMED.get()
    if (type(owner) is not _ResumedTurn or owner.worker is not worker or owner.turn_id != turn_id
            or owner.session.request_id != str(request_id) or owner.phase != "single-pass"):
        raise ValueError("Connected Mini working capture needs the exact ordinary text Resume owner")
    owner.require(brain, turn_id, owner.input_sha256)
    return owner


def mini_connected_settled_recovery_source(worker, brain):
    owner = _RESUMED.get()
    return owner.settled_tools if type(owner) is _ResumedTurn and owner.worker is worker and owner.brain is brain else None


@contextmanager
def observe_mini_connected_recovery_completion(worker, brain, no_effects, settled_tools_closed=None):
    """Borrow the actual resumed Worker action/inbox observation, not trace data."""
    owner = _RESUMED.get()
    if owner is None or owner.worker is not worker or owner.brain is not brain:
        yield
        return
    token = _RECOVERY_OBSERVATION.set((owner, no_effects, settled_tools_closed))
    try:
        yield
    finally:
        _RECOVERY_OBSERVATION.reset(token)


def mini_connected_recovery_completion(brain, receipt, final_trace, *, attention_epoch):
    bound = _RECOVERY_OBSERVATION.get()
    owner = _RESUMED.get()
    if (bound is None or owner is None or bound[0] is not owner or owner.brain is not brain
            or receipt.get("selfWaitId") is not None or receipt.get("generationEnd") == "no-reply"
            or type(final_trace) is not dict or final_trace.get("id") != receipt["traceId"]):
        return None
    clean = all(final_trace.get(name) == [] for name in ("proposed_action_kinds", "tool_observations_used", "sensory_observations_used")) and bound[1]()
    settled = (not clean and owner.settled_tools is not None and receipt.get("generationEnd") in (None, "complete")
        and bound[2] is not None and bound[2](owner.settled_tools) and owner.settled_tools.matches_final_trace(final_trace))
    if not clean and not settled:
        return None
    turn_id, input_sha256 = receipt["turnId"], receipt["inputSha256"]
    checkpoint_id, manifest_sha256 = owner.require(brain, turn_id, input_sha256)
    marker_id = sha256((brain.brain_id + "\0" + turn_id + "\0mini-pause-resume-recovery-v1").encode("utf-8")).hexdigest()
    return {"id": marker_id, "kind": "mini-connected-effect-free-resume", "turn_id": turn_id,
            "created_at": receipt["committedAt"], "attention_epoch": attention_epoch,
            "recovery": {"format": "omni-mini-effect-free-resume", "version": 1, "brainId": brain.brain_id,
                         "turnId": turn_id, "inputSha256": input_sha256, "checkpointId": checkpoint_id,
                         "pausedRootSha256": owner.root_sha256, "manifestSha256": manifest_sha256,
                         "inferenceCount": receipt["inferenceCount"], "completionTraceId": receipt["traceId"],
                         **({"settledReadOnlyTools": True} if settled else {})}}


def update_mini_connected_suspended_worker(worker, brain, manifest, state, request_id, *, method="resume_chat"):
    """Select only the original paused turn's validated Worker inbox update."""
    from dataclasses import replace
    import os
    from .mini_connected_application import MiniConnectedPublicationUncertain, _current, _observed_commit
    from .persistence import atomic_write_json
    from .root_metadata_publication import _bound
    from .unlearning_fence import require_snapshot_source_fence

    mount = getattr(brain, "_mini_connected_mount", None)
    if (mount is None or mount.retiring or mount.request.worker is not worker or worker.brains.get(brain.brain_id) is not brain
            or type(state) is not dict or state.get("brainId") != brain.brain_id or state.get("turnId") != manifest["frontier"]["turnId"]):
        raise ValueError("Connected Mini inbox update needs its exact paused Worker owner")
    with worker._active_request_lock:
        if method not in ("resume_chat", "suspend_instance") or not request_id or worker._active_request != (method, str(request_id)):
            raise ValueError("Connected Mini inbox update is not the original resume or unload dispatch")
    mount.require_owner()
    policy, engine = brain.resource_policy, brain.engine_path
    with policy.reserve_ram(6 * (_bound(manifest) + _bound(state)) + 262144, "Connected Mini suspended inbox selection"):
        root, original_sha = _current(engine, policy)
        if root != mount.checkpoint.selected_root or original_sha != mount.root_sha256:
            raise ValueError("Connected Mini inbox Root changed before staging")
        require_snapshot_source_fence(brain.brain_id, root, engine)
        require_mini_connected_execution_manifest(root, manifest)
        candidate = {**manifest, "worker": state}
        if candidate == manifest:
            return manifest
        wire = _canonical(candidate)
        path = engine / ".execution" / manifest["checkpointId"] / ("m-" + sha256(wire).hexdigest() + ".json")
        policy.require_disk(len(wire) + 65536, "Connected Mini suspended inbox manifest")
        if not os.path.lexists(path):
            atomic_write_json(path, candidate)
        base = {key: value for key, value in root.items() if key != FIELD}
        selected = select_mini_connected_execution_manifest(engine, base, candidate, policy)
        selected_wire = _canonical(selected)
        proposed = sha256(selected_wire).hexdigest()
        policy.require_disk(len(selected_wire), "Connected Mini suspended inbox Root")
        mount.require_owner()
        if _current(engine, policy)[1] != original_sha or worker._cooperative_cancel.is_set():
            raise ValueError("Connected Mini inbox lost its original Root or was cancelled before publication")
        require_snapshot_source_fence(brain.brain_id, root, engine)
        try:
            try:
                atomic_write_json(engine / "brain.json", selected)
            except BaseException:
                observed = _observed_commit(engine, policy, proposed, original_sha)
                if observed is None:
                    raise
            else:
                observed = _observed_commit(engine, policy, proposed, original_sha)
                if observed is None:
                    raise RuntimeError("Connected Mini inbox Root was not selected")
        except MiniConnectedPublicationUncertain:
            mount.retiring = True
            raise
        mount.checkpoint = replace(mount.checkpoint, selected_root=observed.root)
        mount.root_sha256 = observed.root_sha256
        return candidate


def stop_mini_connected_execution(storage, lease, policy, checkpoint_id, turn_id, *, brain=None):
    """Retire the original cursor by one Root CAS; keep the learned and turn artifacts."""
    from dataclasses import replace
    from .brain_lease import BrainOwnerLease
    from .mini_connected_application import MiniConnectedPublicationUncertain, _current, _observed_commit, _storage
    from .persistence import atomic_write_json
    from .unlearning_fence import require_snapshot_source_fence

    engine = _storage(storage)
    if type(lease) is not BrainOwnerLease or lease.storage_path != engine.parent:
        raise ValueError("Connected Mini cursor Stop needs its actual exclusive brain owner")
    lease.assert_exclusive()
    root, previous_sha = _current(engine, policy)
    if root is None:
        raise ValueError("Connected Mini cursor Stop lost its saved Root")
    require_snapshot_source_fence(engine.parent.name, root, engine)
    manifest = read_mini_connected_execution_manifest(engine, root, policy)
    if manifest["checkpointId"] != checkpoint_id or manifest["frontier"]["turnId"] != turn_id:
        raise ValueError("Connected Mini Stop does not name the selected cursor and original turn")
    mount = None if brain is None else getattr(brain, "_mini_connected_mount", None)
    if brain is not None:
        if (mount is None or mount.retiring or mount.request.lease is not lease or mount.root_sha256 != previous_sha
                or mount.checkpoint.selected_root != root or brain.resource_policy is not policy):
            raise ValueError("Connected Mini Stop lost the mounted origin of this cursor")
        mount.require_owner()
    replacement = {key: value for key, value in root.items() if key != FIELD}
    proposed_sha = mini_connected_execution_source(root)
    policy.require_disk(len(_canonical(replacement)), "Connected Mini stopped execution Root selection")
    lease.assert_exclusive()
    if _current(engine, policy)[1] != previous_sha:
        raise ValueError("Connected Mini Stop target changed before Root selection")
    try:
        try:
            atomic_write_json(engine / "brain.json", replacement)
        except BaseException:
            observed = _observed_commit(engine, policy, proposed_sha, previous_sha)
            if observed is None:
                raise
        else:
            observed = _observed_commit(engine, policy, proposed_sha, previous_sha)
            if observed is None:
                raise RuntimeError("Connected Mini Stop did not select the observed Root")
    except MiniConnectedPublicationUncertain:
        if mount is not None:
            mount.retiring = True
        raise
    if mount is not None:
        mount.checkpoint = replace(mount.checkpoint, selected_root=observed.root, suspended_clock=None)
        mount.root_sha256 = observed.root_sha256
        mount.require_owner()
    return observed.root_sha256
