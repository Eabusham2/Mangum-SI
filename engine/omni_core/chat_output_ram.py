"""Explicit reviewed RAM-only adoption by the SAME retained output policy.

The normal serial RPC supplies a source identity and opaque reviewed token,
never a new config or a ceiling. Actual Main-owned ledger provenance plus a
per-request MAC binds the reviewed row; existing leases stay untouched.
"""
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import weakref
from contextlib import ExitStack, contextmanager, nullcontext

_ORIGINS = weakref.WeakKeyDictionary()
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_TOKEN = re.compile(r"[a-f0-9]{32}\Z")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_MAX_INTEGER = (1 << 53) - 1
_BODY_FIELDS = frozenset(("kind", "sourceSha256", "policySha256", "oldEpoch", "newEpoch", "oldBudget",
    "newBudget", "ramPercent", "mainPid", "mainSession", "workerPid"))
_ROW_COLUMNS = ("kind", "source_sha", "policy_sha", "old_epoch", "new_epoch", "old_budget", "new_budget",
    "ram_percent", "main_pid", "main_session", "worker_pid", "body_json", "body_mac")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")


def _integer(value, *, positive=True):
    return type(value) is int and (1 if positive else 0) <= value <= _MAX_INTEGER


def _sha(value): return type(value) is str and _SHA.fullmatch(value) is not None


def _ram(policy):
    manager = policy.device_resources
    entry = None if manager is None else next((value for value in manager.settings["allocations"] if value["deviceId"] == "ram:system"), None)
    if entry is not None and (type(entry) is not dict or set(entry) != {"deviceId", "enabled", "mode", "percent", "autoIncrease"}):
        raise ValueError("retained RAM policy has no exact existing system allocation")
    return {"share": policy.configured_system_ram_share_percent, "entry": None if entry is None else dict(entry),
        "managerId": None if manager is None else id(manager), "owner": policy.shared_resource_owner_id,
        "executionDevice": policy.execution_device}


def _policy_sha(ram): return hashlib.sha256(canonical(ram)).hexdigest()


def _declaration(database, scope):
    if not database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='active_runtime_ram'").fetchone(): return None
    header = database.execute("SELECT TYPEOF(budget),TYPEOF(epoch),TYPEOF(pid),LENGTH(CAST(session AS BLOB)) "
        "FROM active_runtime_ram WHERE owner=?", (scope.brain_id,)).fetchone()
    if header is None or header[:3] != ("integer", "integer", "integer") or type(header[3]) is not int or not 1 <= header[3] <= 128:
        raise ValueError("retained output has no bounded Main-selected RAM declaration")
    row = database.execute("SELECT budget,epoch,pid,session FROM active_runtime_ram WHERE owner=?", (scope.brain_id,)).fetchone()
    if (row is None or not all(_integer(value) for value in row[:3])
            or type(row[3]) is not str or _IDENTIFIER.fullmatch(row[3]) is None):
        raise ValueError("retained output has no actual Main-selected RAM declaration")
    return {"budget": row[0], "epoch": row[1], "mainPid": row[2], "mainSession": row[3]}


def _inventory(database, scope, declaration):
    session, main_pid = declaration["mainSession"], declaration["mainPid"]
    if (not database.execute("SELECT 1 FROM managed_process_sessions WHERE session=? AND main_pid=?", (session, main_pid)).fetchone()
            or not database.execute("SELECT 1 FROM managed_process_inventory WHERE session=? AND owner=? AND pid=?",
                (session, scope.brain_id, os.getpid())).fetchone()):
        raise ValueError("RAM review lost its actual Main/Worker process ownership")


def _ledger_identity(scope):
    ledger = scope.policy.shared_ledger
    path = Path(ledger.path)
    stat = path.stat()
    return id(ledger), str(path), stat.st_dev, stat.st_ino


def pin_chat_output_ram_origin(scope):
    from .chat_output_custody import require_chat_output_request
    require_chat_output_request(scope)
    if scope in _ORIGINS: return
    # The reader/window exists before generation. No replacement policy, new
    # device or generic configuration callback is involved in this scalar pin.
    scope.require_source_reader(scope.source_reader)
    with scope.policy.shared_ledger._transaction() as database:
        declaration = _declaration(database, scope)
        if declaration is not None: _inventory(database, scope, declaration)
    if declaration is None: return  # Standalone library/component, no Main grant.
    scope.require()
    _ORIGINS[scope] = {"declaration": declaration, "ram": _ram(scope.policy), "secret": secrets.token_bytes(32),
        "source": None, "lastToken": None, "lastAck": None, "lastBody": None, "phase": None,
        "readerId": id(scope.source_reader), "ledger": _ledger_identity(scope)}


def retire_chat_output_ram_origin(scope): _ORIGINS.pop(scope, None)


def _source(worker, brain, params):
    from .chat_output_custody import (chat_output_finalization_origin, _delivery_target, ChatOutputMaterializationPermit,
        ChatOutputCustodian, _PERMITS, _CUSTODIANS, require_no_pending_chat_output_checkpoint)
    require_no_pending_chat_output_checkpoint(brain)
    if (type(params) is not dict or set(params) != {"format", "version", "brainId", "storagePath", "source"}
            or params["format"] != "omni-chat-output-ram-source" or type(params["version"]) is not int or params["version"] != 1
            or params["brainId"] != brain.brain_id or type(params["storagePath"]) is not str
            or not Path(params["storagePath"]).is_absolute()
            or Path(params["storagePath"]) != Path(brain.engine_path).parent):
        raise ValueError("RAM review changed its exact loaded original output source")
    scope = chat_output_finalization_origin(brain)
    if scope is None or scope.worker is not worker or scope.root is not brain or scope.retirement_required:
        raise ValueError("RAM review has no actual retained request/result owner")
    source = params["source"]
    if type(source) is not dict: raise ValueError("RAM review needs its exact retained source kind")
    if source.get("kind") == "retained-output":
        expected = {"kind": "retained-output", "originalRequestId": scope.request_id, "originalMethod": scope.method,
            "turnId": scope.turn_id, "inputSha256": scope.input_sha256, "executionId": scope.execution_id, "resumeId": scope.resume_id}
        permit = scope.permit
        if source != expected or set(source) != set(expected) or type(permit) is not ChatOutputMaterializationPermit or permit not in _PERMITS:
            raise ValueError("RAM review cannot adopt another original finalization")
        if scope.result is None: permit.require()
    elif source.get("kind") == "committed-body":
        if set(source) != {"kind", "delivery"}: raise ValueError("RAM review changed its committed result fields")
        target = _delivery_target(source["delivery"])
        owner = scope.custodian
        if type(owner) is not ChatOutputCustodian or owner not in _CUSTODIANS or owner.target != target:
            raise ValueError("RAM review has no actual original committed body")
        owner.require()
    else: raise ValueError("RAM review has no supported actual output boundary")
    origin = _ORIGINS.get(scope)
    if origin is None: raise ValueError("RAM review was not pinned before this actual generation")
    scope.require()
    if _ledger_identity(scope) != origin["ledger"]:
        raise ValueError("RAM review changed its actual original ledger owner/file")
    if scope.result is None:
        cursor = None if scope.permit is None else scope.permit.finalization_cursor
        from .execution_checkpoint import ordinary_completion_owner
        completion = ordinary_completion_owner(cursor)
        from .root_result_handoff import root_result_handoff_for
        handoff = root_result_handoff_for(cursor) if cursor is not None and cursor._state == "local" else None
        if completion is not None:
            with completion.completion_admission_guard(): pass
        elif handoff is not None and handoff.result is not None:
            # Genuine post-learning RESULT custody is not a claim that the
            # original model/Tensor source still has its pre-learning bytes.
            with handoff.admission_guard(): pass
        else:
            if scope.source_reader is None or id(scope.source_reader) != origin["readerId"]:
                raise ValueError("RAM review changed its actual original prepared source reader")
            scope.require_source_reader(scope.source_reader)
    if _ram(scope.policy) != origin["ram"]: raise ValueError("retained output RAM policy changed outside explicit reviewed adoption")
    source_sha = hashlib.sha256(canonical(params)).hexdigest()
    if origin["source"] is not None and origin["source"] != source_sha:
        # Stage1/2 may legitimately become the same actual committed result.
        # The source key is renewed only by the real owner after body sealing.
        if source.get("kind") != "committed-body" or scope.custodian is None: raise ValueError("RAM review changed its actual retained source")
    return scope, origin, source_sha


@contextmanager
def _operation(origin, phase):
    if origin["phase"] is not None: raise RuntimeError("cannot reenter an actual output RAM review")
    origin["phase"] = phase
    try: yield
    finally: origin["phase"] = None


def _source_guard(scope):
    permit = scope.permit
    cursor = None if permit is None else permit.finalization_cursor
    from .execution_checkpoint import ordinary_completion_owner
    completion = ordinary_completion_owner(cursor)
    if completion is not None and (scope.custodian is None or scope.custodian.target is None):
        return completion.completion_admission_guard()
    if cursor is not None and cursor._state == "local":
        from .root_result_handoff import root_result_handoff_for
        handoff = root_result_handoff_for(cursor)
        if handoff is not None and handoff.result is not None:
            return handoff.admission_guard()  # Exact POST-learning result, not prelearning source bytes.
    return cursor.admission_guard() if cursor is not None and not getattr(cursor, "_closed", True) else nullcontext()


def chat_output_ram_source(worker, brain, params):
    scope, origin, source_sha = _source(worker, brain, params)
    with _operation(origin, "source"), _source_guard(scope):
        with scope.policy.shared_ledger._transaction() as database:
            current = _declaration(database, scope)
            if current != origin["declaration"]: raise ValueError("RAM query cannot adopt an unrelated later resource epoch")
            _inventory(database, scope, current)
        scope.require()
        ack = {"format": "omni-chat-output-ram-source-ack", "version": 1, "brainId": scope.brain_id,
            "sourceSha256": source_sha, "policySha256": _policy_sha(origin["ram"]),
            "reviewKey": origin["secret"].hex(), "workerPid": os.getpid(), **current}
    origin["source"] = source_sha
    return ack


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError("RAM signed body repeats a field")
        result[key] = value
    return result


def _review_row(database, scope, token, secret):
    if not database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_output_ram_reviews'").fetchone():
        raise ValueError("RAM review token has no actual Main-owned declaration")
    # Check scalar lengths/types BEFORE retrieving SQL-controlled text. A raw
    # SQL edit must not materialize an unbounded JSON/MAC/session string first.
    sizes = database.execute("SELECT " + ",".join("LENGTH(CAST(" + name + " AS BLOB))" for name in _ROW_COLUMNS)
        + " FROM chat_output_ram_reviews WHERE token=? AND owner=?", (token, scope.brain_id)).fetchone()
    if (sizes is None or any(type(size) is not int or size < 1 for size in sizes)
            or sizes[0] > 11 or sizes[1:3] != (64, 64) or sizes[3] > 16 or sizes[4] > 16
            or sizes[5] > 16 or sizes[6] > 16 or sizes[7] > 32 or sizes[8] > 16
            or sizes[9] > 128 or sizes[10] > 16 or sizes[11] > 4096 or sizes[12] != 64):
        raise ValueError("RAM review row exceeds its bounded signed scalar declaration")
    row = database.execute("SELECT " + ",".join(_ROW_COLUMNS)
        + " FROM chat_output_ram_reviews WHERE token=? AND owner=?", (token, scope.brain_id)).fetchone()
    if row is None or type(row[11]) is not str or not _sha(row[12]):
        raise ValueError("RAM review changed its actual signed body/MAC types")
    encoded = row[11].encode("utf8")
    if len(encoded) > 4096 or not hmac.compare_digest(hmac.new(secret, encoded, hashlib.sha256).hexdigest(), row[12]):
        raise ValueError("RAM review row changed its actual signed original policy/source transition")
    try: body = json.loads(row[11], object_pairs_hook=_unique_object,
        parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite signed RAM value")))
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError("RAM review has no exact closed signed body") from error
    if (type(body) is not dict or set(body) != _BODY_FIELDS or body["kind"] not in ("increase", "restoration")
            or not _sha(body["sourceSha256"]) or not _sha(body["policySha256"])
            or any(not _integer(body[name]) for name in ("oldEpoch", "newEpoch", "oldBudget", "newBudget", "mainPid", "workerPid"))
            or type(body["ramPercent"]) not in (int, float) or not math.isfinite(body["ramPercent"])
            or type(body["mainSession"]) is not str or _IDENTIFIER.fullmatch(body["mainSession"]) is None):
        raise ValueError("RAM review has unsupported signed fields or numeric geometry")
    # SQLite REAL90.0 and Main's signed JSON90 are the same scalar, but NOT
    # the same bytes. Authenticate exact text first; never reserialize REALs.
    values = tuple(body[name] for name in ("kind", "sourceSha256", "policySha256", "oldEpoch", "newEpoch", "oldBudget",
        "newBudget", "ramPercent", "mainPid", "mainSession", "workerPid"))
    if row[:11] != values:
        raise ValueError("RAM review scalar columns differ from its exact signed body")
    return body, row[11]


def apply_chat_output_ram_review(worker, brain, params):
    if (type(params) is not dict or set(params) != {"format", "version", "brainId", "storagePath", "source", "reviewToken"}
            or params["format"] != "omni-chat-output-ram-review" or type(params["reviewToken"]) is not str or not _TOKEN.fullmatch(params["reviewToken"])):
        raise ValueError("RAM review accepts only its opaque actual reviewed token")
    query = {key: value for key, value in params.items() if key != "reviewToken"}; query["format"] = "omni-chat-output-ram-source"
    scope, origin, source_sha = _source(worker, brain, query)
    applied = False
    try:
        with _operation(origin, "review"), ExitStack() as source_stack:
            # Freeze originals BEFORE the ledger context can perform IO or a
            # resource observer. Keep that guard through all failure cleanup.
            source_stack.enter_context(_source_guard(scope))
            with scope.policy.shared_ledger._transaction() as database:
                body, encoded = _review_row(database, scope, params["reviewToken"], origin["secret"])
                current = _declaration(database, scope)
                if current != {"epoch": body["newEpoch"], "budget": body["newBudget"], "mainPid": body["mainPid"], "mainSession": body["mainSession"]}:
                    raise ValueError("RAM review does not match the actual selected Main declaration")
                _inventory(database, scope, current)
                if body["sourceSha256"] != source_sha or body["workerPid"] != os.getpid():
                    raise ValueError("RAM review changed its actual original source/Worker identity")
                if origin["lastToken"] == params["reviewToken"]:
                    if (encoded != origin["lastBody"] or current != origin["declaration"]
                            or origin["lastAck"]["sourceSha256"] != source_sha):
                        raise ValueError("RAM review retry lost its exact current applied transition")
                    return dict(origin["lastAck"])
                previous = origin["declaration"]
                if (body["policySha256"] != _policy_sha(origin["ram"])
                        or body["oldEpoch"] != previous["epoch"] or body["oldBudget"] != previous["budget"]
                        or body["mainPid"] != previous["mainPid"] or body["mainSession"] != previous["mainSession"]
                        or body["newEpoch"] <= body["oldEpoch"]):
                    raise ValueError("RAM review row changed its actual signed original policy/source transition")
                if body["kind"] == "increase":
                    if body["newBudget"] <= body["oldBudget"] or not 30 <= body["ramPercent"] <= 100:
                        raise ValueError("RAM increase must strictly raise the actual reviewed budget")
                elif body["newBudget"] != body["oldBudget"] or body["ramPercent"] != origin["ram"]["share"]:
                    raise ValueError("RAM restoration must preserve its original actual budget/policy")
                scope.require()
                policy, ram = scope.policy, _ram(scope.policy)
                if ram != origin["ram"]: raise ValueError("RAM policy changed during actual reviewed adoption")
                manager = policy.device_resources
                entry = None if manager is None else next((value for value in manager.settings["allocations"] if value["deviceId"] == "ram:system"), None)
                if entry is not None and not entry["enabled"]:
                    raise ValueError("RAM review cannot enable a disabled memory allocation")
                next_ram = {**ram, "entry": None if ram["entry"] is None else dict(ram["entry"])}
                next_share = float(body["ramPercent"])
                if body["kind"] == "increase":
                    next_ram["share"] = next_share
                    if next_ram["entry"] is not None: next_ram["entry"].update(mode="manual", percent=body["ramPercent"])
                ack = {"format": "omni-chat-output-ram-review-ack", "version": 1, "brainId": scope.brain_id,
                    "kind": body["kind"], "reviewToken": params["reviewToken"], "sourceSha256": source_sha,
                    "epoch": current["epoch"], "budget": current["budget"]}
                # Prebuild the retry receipt before the source guard's final
                # byte reread. No policy mutation can precede that successful
                # after-check, even if a ledger callback changes .data aliases.
                returned_ack = dict(ack)
                source_stack.close()  # Final raw-byte after-check, BEFORE adoption.
                # Same serial neural owner + held SQLite transaction. From
                # here to publication there is no quota/source callback/read.
                if body["kind"] == "increase":
                    if entry is not None: entry.update(mode="manual", percent=body["ramPercent"])
                    policy.configured_system_ram_share_percent = next_share
                origin["ram"], origin["declaration"], origin["source"] = next_ram, current, source_sha
                origin["lastToken"], origin["lastAck"], origin["lastBody"] = params["reviewToken"], ack, encoded
                applied = True
        return returned_ack
    except BaseException as error:
        if applied:
            # A read-transaction/transport ACK fault after the actual local
            # adoption is not permission to undo policy or drop its receipt.
            error.chat_output_ram_applied = True
            error.retirement_owner = scope
            error.data = {"chatOutputRamReviewApplied": True, "committed": True,
                "brainId": scope.brain_id, "reviewToken": params["reviewToken"], "sourceSha256": source_sha}
        raise
