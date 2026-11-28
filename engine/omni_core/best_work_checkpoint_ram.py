"""A signed RAM-only change on the same live Worker holding a selected Start.

The original suspension, not a later restore or a caller's checkpoint ID,
pins the source. No checkpoint tensors, final result, new policy or lease are
opened by either review RPC.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import threading
import weakref

from .best_work_boundary import best_work_deferred_protocol, pending_best_work_deferred_action
from .chat_output_ram import (_ORIGINS, _TOKEN, _declaration, _inventory, _ledger_identity, _operation,
    _policy_sha, _ram, _review_row, _sha, _unique_object, canonical)


_SOURCE = "omni-best-work-checkpoint-ram-source"
_REVIEW = "omni-best-work-checkpoint-ram-review"
_SLOT = "_best_work_selected_start_ram_origin"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def _ram_entry(policy):
    manager = policy.device_resources
    return None if manager is None else next((row for row in manager.settings["allocations"] if row["deviceId"] == "ram:system"), None)


def _stamp(path, *, optional=False):
    from .ultra_state_store import _regular, _safe_ancestors
    _safe_ancestors(path.parent)
    try: info = path.lstat()
    except FileNotFoundError:
        if optional: return None
        raise
    _regular(info)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _verify_files(files, absent):
    if (any(_stamp(path, optional=True) != stamp for path, stamp in files)
            or any(_stamp(path, optional=True) is not None for path in absent)):
        raise ValueError("selected Start RAM review lost its exact current checkpoint")


def _selector(path, brain_id, checkpoint):
    """Read the existing Store's small, atomically published pointer only."""
    stamp = _stamp(path)
    if not 0 < stamp[2] <= 512: raise ValueError("selected Start has no bounded current checkpoint selector")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream: raw = stream.read(513)
    if len(raw) != stamp[2] or _stamp(path) != stamp:
        raise ValueError("selected Start checkpoint selector changed during its bounded read")
    pointer = json.loads(raw, object_pairs_hook=_unique_object)
    if (type(pointer) is not dict or set(pointer) != {"brainId", "checkpointId", "manifestSha256"}
            or pointer["brainId"] != brain_id or pointer["checkpointId"] != checkpoint or not _sha(pointer["manifestSha256"])):
        raise ValueError("selected Start checkpoint is no longer the actual Store selection")
    return stamp, pointer["manifestSha256"]


def _entry_identity(entry):
    return tuple(entry.get(key) for key in ("id", "parentId", "rootTurnId", "originalTurnId", "status",
        "resumeEnginePath", "resumeCheckpointId", "resumeManifestSha256"))


def _inherited_entry(root, execution_id):
    queue = getattr(root, "connected_executions", None)
    entries = queue.get("entries") if type(queue) is dict else None
    rows = [] if type(entries) is not list else [row for row in entries if row.get("id") == execution_id]
    if len(rows) != 1: raise ValueError("selected Start RAM review lost its exact inherited queue owner")
    return rows[0]


def _checkpoint_files(scope, checkpoint, action_id, visible_id):
    from .connected_execution import _inside, inherited_action_id
    from .execution_checkpoint import UNSELECTED_FILE
    from .ultra_parent_rebind import _file

    root, execution = scope.root, scope.execution_session
    engine = Path(root.engine_path)
    root_head = engine / "brain.json"
    files, entry_identity = [(root_head, _stamp(root_head))], None
    author = root.brain_id
    digest, child_metadata_sha = None, None
    if execution is None:
        if visible_id != action_id:
            raise ValueError("ordinary selected Start has another action identity")
        mounted = getattr(root, "_mini_connected_mount", None)
        if mounted is not None:
            from .mini_connected_execution_selection import require_mini_connected_execution_selection
            from .unlearning_fence import require_snapshot_source_fence

            if (scope.brain is not root or mounted.retiring or mounted.request.worker is not scope.worker
                    or mounted.checkpoint.decoder is not root.decoder or root.resource_policy is not scope.policy):
                raise ValueError("Connected Mini selected Start lost its original mounted parent")
            mounted.require_owner()
            original = mounted.checkpoint.selected_root
            selected = require_mini_connected_execution_selection(original)
            if (selected["checkpointId"] != checkpoint or selected["turnId"] != scope.turn_id
                    or original["brain_id"] != author):
                raise ValueError("Connected Mini Start does not own the exact selected Root cursor")
            require_snapshot_source_fence(author, original, engine)
            directory = engine / ".execution" / checkpoint
            manifest = directory / ("m-" + selected["manifestSha256"] + ".json")
            files = [(root_head, _file(root_head, expected=mounted.root_sha256)[0]),
                     (manifest, _file(manifest, expected=selected["manifestSha256"])[0])]
            # Connected Mini has only the authority selected in brain.json.
            # A derived legacy active.json may not compete with it.
            absent = (directory.parent / "active.json", directory / UNSELECTED_FILE, directory / "PASSIVE.json")
            _verify_files(files, absent)
            return tuple(files), absent, None
    else:
        entry = _inherited_entry(root, scope.execution_id)
        if (entry != execution.entry or entry["status"] != "suspended" or entry["resumeCheckpointId"] != checkpoint
                or entry["rootTurnId"] != scope.turn_id or entry["originalTurnId"] != execution.original_turn_id
                or visible_id != inherited_action_id(root.brain_id, scope.execution_id, action_id)
                or scope.brain.resource_policy is not scope.policy or getattr(root, "_connected_recovery_required", False)):
            raise ValueError("inherited selected Start has no exact current Root/source checkpoint")
        entry_identity = _entry_identity(entry)
        engine, author = _inside(root.storage_path, entry["resumeEnginePath"]), entry["parentId"]
        digest = entry["resumeManifestSha256"]
        proof = entry.get("ultraNativeResume")
        if proof is not None:
            alias = {"sourceActionId": action_id, "rootActionId": visible_id, "rootBrainId": root.brain_id,
                "rootTurnId": scope.turn_id, "rootExecutionId": scope.execution_id}
            if (proof["version"] != 4 or alias not in proof["actionAliases"]
                    or not any(row["sourceActionId"] == action_id for row in proof["effectOutbox"])):
                raise ValueError("inherited selected Start lost its actual pending root alias/outbox")
            child_metadata_sha = proof["currentMetadataSha256"]
        child_head = engine / "brain.json"
        files.append((child_head, _stamp(child_head) if child_metadata_sha is None else _file(child_head, expected=child_metadata_sha)[0]))
    active = engine / ".execution" / "active.json"
    if child_metadata_sha is not None:
        # Ultra CURRENT child brain.json is authoritative; its derived active
        # pointer may not be present in the immutable copied generation.
        files.append((active, _stamp(active, optional=True)))
    else:
        stamp, selected = _selector(active, author, checkpoint)
        if digest is not None and selected != digest:
            raise ValueError("inherited selected Start Store differs from the sealed Root queue")
        files.append((active, stamp))
        digest = selected
    directory = active.parent / checkpoint
    if not _sha(digest): raise ValueError("selected Start lacks a sealed checkpoint manifest")
    manifest = directory / ("m-" + digest + ".json")
    files.append((manifest, _file(manifest, expected=digest)[0]))
    absent = (directory / UNSELECTED_FILE, directory / "PASSIVE.json")
    _verify_files(files, absent)
    return tuple(files), absent, entry_identity


def pin_best_work_checkpoint_ram(scope, worker_state, checkpoint, action_id, visible_id):
    """Called only at Worker publication after the real decoder/inbox Store cut."""
    from .chat_output_custody import require_chat_output_request
    from .offload import NeuralStateResourcePause
    from .unlearning_fence import SourceCleanupRequired
    old = _ORIGINS.get(scope)  # Already captured by the exact request before generation, no new quota callback.
    if old is None: return
    action = next((row for row in worker_state["actions"] if row.get("actionId") == action_id), None)
    if best_work_deferred_protocol(action) != ("agent.fork", "start"): return
    require_chat_output_request(scope)
    root, worker, policy = scope.root, scope.worker, scope.policy
    root.__dict__.pop(_SLOT, None)
    try:
        source_turn = scope.turn_id if scope.execution_session is None else scope.execution_session.original_turn_id
        if (type(checkpoint) is not str or not _TOKEN.fullmatch(checkpoint) or not _TOKEN.fullmatch(visible_id)
                or worker_state["brainId"] != scope.brain.brain_id or worker_state["turnId"] != source_turn
                or pending_best_work_deferred_action(worker_state) != action_id or _ram(policy) != old["ram"]
                or _ledger_identity(scope) != old["ledger"] or policy.shared_resource_owner_id != root.brain_id):
            raise ValueError("selected Start no longer owns its actual request and original RAM allocation")
        files, absent, inherited = _checkpoint_files(scope, checkpoint, action_id, visible_id)
        query = {"format": _SOURCE, "version": 1, "brainId": root.brain_id, "storagePath": str(Path(root.engine_path).parent),
            "source": {"kind": "selected-start", "turnId": scope.turn_id, "checkpointId": checkpoint,
                "actionId": visible_id, "inheritedExecutionId": scope.execution_id}}
        root.__dict__[_SLOT] = {"query": query, "source": hashlib.sha256(canonical(query)).hexdigest(), "brain_id": root.brain_id,
            "workerId": id(worker), "rootId": id(root), "policy": weakref.ref(policy), "configId": id(root.config), "entryId": id(_ram_entry(policy)),
            "thread": threading.get_ident(), "workerPid": os.getpid(), "files": files, "absent": absent, "inherited": inherited,
            "declaration": dict(old["declaration"]), "ledger": old["ledger"], "ledgerOwner": policy.shared_ledger,
            "ram": old["ram"], "secret": secrets.token_bytes(32),
            "queried": False, "lastToken": None, "lastAck": None, "lastBody": None, "phase": None}
    except (OSError, ValueError, NeuralStateResourcePause, SourceCleanupRequired):
        # A refused RAM-review witness does not alter the already selected
        # suspension or turn it into an exception that reopens generation.
        return


def _origin(worker, params, *, apply=False):
    fields = {"format", "version", "brainId", "storagePath", "source"}
    if (type(params) is not dict or set(params) != fields | ({"reviewToken"} if apply else set())
            or params["format"] != (_REVIEW if apply else _SOURCE) or type(params["version"]) is not int or params["version"] != 1
            or type(params["brainId"]) is not str or not _ID.fullmatch(params["brainId"]) or type(params["storagePath"]) is not str
            or apply and (type(params["reviewToken"]) is not str or not _TOKEN.fullmatch(params["reviewToken"]))):
        raise ValueError("selected Start RAM review needs only its exact checkpoint source and opaque reviewed token")
    source = params["source"]
    if (type(source) is not dict or set(source) != {"kind", "turnId", "checkpointId", "actionId", "inheritedExecutionId"}
            or source["kind"] != "selected-start" or type(source["turnId"]) is not str or not _ID.fullmatch(source["turnId"])
            or any(type(source[name]) is not str or not _TOKEN.fullmatch(source[name]) for name in ("checkpointId", "actionId"))
            or source["inheritedExecutionId"] is not None and not _sha(source["inheritedExecutionId"])):
        raise ValueError("selected Start RAM review changed its closed selected-action identity")
    root = worker.brains.get(params["brainId"]) if worker.worker_role == "neural" else None
    origin = None if root is None else root.__dict__.get(_SLOT)
    query = {**params, "format": _SOURCE}
    query.pop("reviewToken", None)
    if origin is None or query != origin["query"] or apply and not origin["queried"]:
        raise ValueError("selected Start RAM review has no actual same-Worker held checkpoint")
    return root, origin


def _require(worker, root, origin):
    policy, brain_id = root.resource_policy, origin["brain_id"]
    ledger = origin["ledgerOwner"]
    ledger_path = Path(ledger.path)
    stat = ledger_path.stat()
    active = any(owner == brain_id for owner, _turn in worker._chat_steering)
    if (origin["workerId"] != id(worker) or origin["rootId"] != id(root) or origin["workerPid"] != os.getpid()
            or origin["thread"] != threading.get_ident() or worker.brains.get(brain_id) is not root or root.brain_id != brain_id
            or root.__dict__.get(_SLOT) is not origin or origin["policy"]() is not policy or id(root.config) != origin["configId"]
            or id(_ram_entry(policy)) != origin["entryId"] or _ram(policy) != origin["ram"]
            or policy._shared_ledger_instance is not ledger or not policy._shared_owner_registered
            or (id(ledger), str(ledger_path), stat.st_dev, stat.st_ino) != origin["ledger"]
            or str(Path(root.engine_path).parent) != origin["query"]["storagePath"] or active
            or getattr(root, "_connected_execution_active", None) is not None or getattr(root, "_connected_recovery_required", False)):
        raise ValueError("selected Start RAM review lost its same loaded quiescent Worker/policy")
    execution = origin["query"]["source"]["inheritedExecutionId"]
    if execution is not None and _entry_identity(_inherited_entry(root, execution)) != origin["inherited"]:
        raise ValueError("selected Start RAM review no longer owns the original inherited queue selection")
    mounted = getattr(root, "_mini_connected_mount", None)
    if mounted is not None:
        from .mini_connected_execution_selection import require_mini_connected_execution_selection
        from .unlearning_fence import require_snapshot_source_fence

        if mounted.retiring or mounted.request.worker is not worker:
            raise ValueError("selected Start RAM review lost its Connected Mini mount")
        mounted.require_owner()
        original = mounted.checkpoint.selected_root
        selected = require_mini_connected_execution_selection(original)
        if (selected["checkpointId"], selected["turnId"]) != (origin["query"]["source"]["checkpointId"], origin["query"]["source"]["turnId"]):
            raise ValueError("selected Start RAM review no longer names the exact Connected Mini cursor")
        require_snapshot_source_fence(brain_id, original, Path(root.engine_path))
    _verify_files(origin["files"], origin["absent"])


def best_work_checkpoint_ram_source(worker, params):
    root, origin = _origin(worker, params)
    # Same lock order as normal control admission (steering, then ledger).
    with worker._steering_lock, _operation(origin, "source"):
        _require(worker, root, origin)
        with origin["ledgerOwner"]._transaction() as database:
            current = _declaration(database, root)
            if current != origin["declaration"]:
                raise ValueError("selected Start cannot adopt an unrelated later Main RAM epoch")
            _inventory(database, root, current)
            _require(worker, root, origin)
        origin["queried"] = True
        return {"format": _SOURCE + "-ack", "version": 1, "brainId": root.brain_id,
            "sourceSha256": origin["source"], "policySha256": _policy_sha(origin["ram"]),
            "reviewKey": origin["secret"].hex(), "workerPid": origin["workerPid"], **current}


def apply_best_work_checkpoint_ram_review(worker, params):
    root, origin = _origin(worker, params, apply=True)
    policy, token = root.resource_policy, params["reviewToken"]
    applied = False
    try:
        with worker._steering_lock, _operation(origin, "review"):
            _require(worker, root, origin)
            with origin["ledgerOwner"]._transaction() as database:
                body, encoded = _review_row(database, root, token, origin["secret"])
                current = _declaration(database, root)
                expected = {"epoch": body["newEpoch"], "budget": body["newBudget"],
                    "mainPid": body["mainPid"], "mainSession": body["mainSession"]}
                if current != expected or body["sourceSha256"] != origin["source"] or body["workerPid"] != origin["workerPid"]:
                    raise ValueError("selected Start RAM review changed its actual selected Main declaration/Worker/source")
                _inventory(database, root, current)
                if origin["lastToken"] == token:
                    if encoded != origin["lastBody"] or current != origin["declaration"]:
                        raise ValueError("selected Start RAM retry lost its exact applied transition")
                    _require(worker, root, origin)
                    return dict(origin["lastAck"])
                old, ram = origin["declaration"], origin["ram"]
                if (body["policySha256"] != _policy_sha(ram) or body["newEpoch"] <= body["oldEpoch"]
                        or old != {"epoch": body["oldEpoch"], "budget": body["oldBudget"],
                            "mainPid": body["mainPid"], "mainSession": body["mainSession"]}):
                    raise ValueError("selected Start RAM review changed its actual signed original policy/epoch")
                percent, entry = body["ramPercent"], _ram_entry(policy)
                if entry is not None and not entry["enabled"]:
                    raise ValueError("selected Start RAM review cannot enable a disabled allocation")
                next_ram = ram
                if body["kind"] == "increase":
                    if body["newBudget"] <= body["oldBudget"] or not 30 <= percent <= 100:
                        raise ValueError("selected Start RAM increase must strictly raise the reviewed budget")
                    next_ram = {**ram, "share": float(percent),
                        "entry": None if entry is None else {**entry, "mode": "manual", "percent": percent}}
                elif body["newBudget"] != body["oldBudget"] or percent != ram["share"]:
                    raise ValueError("selected Start restoration must preserve its original reviewed RAM budget/policy")
                ack = {"format": _REVIEW + "-ack", "version": 1, "brainId": root.brain_id, "kind": body["kind"],
                    "reviewToken": token, "sourceSha256": origin["source"], "epoch": current["epoch"], "budget": current["budget"]}
                returned = dict(ack)
                _require(worker, root, origin)  # Same checkpoint after all ledger activity, BEFORE the scalar write.
                if body["kind"] == "increase":
                    if entry is not None: entry.update(mode="manual", percent=percent)
                    policy.configured_system_ram_share_percent = next_ram["share"]
                origin["ram"], origin["declaration"] = next_ram, current
                origin["lastToken"], origin["lastBody"], origin["lastAck"] = token, encoded, ack
                applied = True
        return returned
    except BaseException as error:
        if applied: error.best_work_checkpoint_ram_applied = True  # ACK faults never undo the real scalar change.
        raise
