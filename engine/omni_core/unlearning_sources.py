"""Loaded-owner source inspection and exact native token accounting.

These entrypoints are read-only. Selection, consent and durable exclusions are
separate; returning a source page or a token count never authorizes deletion.
"""
import hashlib
import json
import marshal

from .tokenizer import ByteTokenizer
from .weight_programming import _checksum, _text


def _canonical_hash(value):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def _owner(brain, params, required, optional=()):
    if (type(params) is not dict or not set(required) <= set(params)
            or set(params) - set(required) - set(optional)):
        raise ValueError("native unlearning request contains unsupported source fields")
    brain_id = _text(params["brainId"], "Native brain", identifier=True)
    request_id = _text(params["requestId"], "Native request", identifier=True)
    if brain_id != brain.brain_id:
        raise ValueError("native unlearning source request changed its loaded owner")
    marker = getattr(brain, "unlearningSourceFence", None)
    if marker is not None:
        from .unlearning_fence import read_source_fence
        read_source_fence(brain_id, policy=getattr(brain, "resource_policy", None), marker=marker)
    return brain_id, request_id


def _unicode(value):
    if type(value) is not str or any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError("token accounting requires exact valid Unicode text")
    return value


def _stop(cancelled):
    if cancelled(): raise InterruptedError("native unlearning source read stopped")


def tokenizer_fingerprint(tokenizer):
    if (type(tokenizer) is not ByteTokenizer or getattr(tokenizer.encode, "__self__", None) is not tokenizer
            or getattr(tokenizer.encode, "__func__", None) is not ByteTokenizer.encode):
        raise ValueError("token accounting requires this loaded brain's actual native tokenizer")
    fields = ("pad_id", "bos_id", "eos_id", "byte_offset", "human_id", "brain_id", "vocab_size")
    controls = {name: getattr(tokenizer, name) for name in fields}
    if any(type(value) is not int for value in controls.values()):
        raise ValueError("native tokenizer controls changed their exact integer representation")
    digest = hashlib.sha256(b"omni-native-tokenizer-runtime-v1\0")
    digest.update(marshal.dumps(ByteTokenizer.encode.__code__))
    digest.update(_canonical_hash(controls).encode("ascii"))
    return digest.hexdigest()


def count_removed_tokens(brain, params, *, cancelled=lambda: False):
    brain_id, request_id = _owner(brain, params, {"brainId", "requestId", "blocks"})
    blocks = params["blocks"]
    if type(blocks) is not list:
        raise ValueError("native removed-text token blocks must be an explicit array")
    seen, characters = set(), 0
    for block in blocks:
        if type(block) is not dict or set(block) != {"id", "beforeText", "afterText"}:
            raise ValueError("native token block needs its exact id, removed text and replacement text")
        identifier = _text(block["id"], "Token block")
        if identifier in seen: raise ValueError("native token blocks repeat a source identity")
        seen.add(identifier)
        characters += len(_unicode(block["beforeText"])) + len(_unicode(block["afterText"]))
    amount = 65536 + len(blocks) * 2048 + characters * 320
    if amount > (1 << 53) - 1:
        raise ValueError("native token accounting exceeds exact resource arithmetic")
    original = tuple((block, block["id"], block["beforeText"], block["afterText"]) for block in blocks)
    _stop(cancelled)
    before = _checksum(brain)
    with brain.resource_policy.reserve_ram(amount, "Exact removed-chat native token accounting"):
        if (len(blocks) != len(original) or any(actual is not prior or actual != {
                "id": identifier, "beforeText": old, "afterText": replacement}
                for actual, (prior, identifier, old, replacement) in zip(blocks, original))):
            raise RuntimeError("native removed-text inputs changed during admission")
        input_sha = _canonical_hash(params)
        fingerprint = tokenizer_fingerprint(brain.tokenizer)
        result, total_before, total_after = [], 0, 0
        for block in blocks:
            _stop(cancelled)
            original = len(brain.tokenizer.encode(block["beforeText"], add_bos=False, add_eos=False, max_length=0))
            replacement = len(brain.tokenizer.encode(block["afterText"], add_bos=False, add_eos=False, max_length=0))
            total_before += original
            total_after += replacement
            result.append({"id": block["id"], "beforeTokens": original, "afterTokens": replacement,
                "removedTokens": original})
        if _canonical_hash(params) != input_sha or tokenizer_fingerprint(brain.tokenizer) != fingerprint:
            raise RuntimeError("native token inputs or tokenizer changed during exact accounting")
    after = _checksum(brain)
    if after != before: raise RuntimeError("native token counting changed learned parameters")
    _stop(cancelled)
    return {"format": "omni-native-unlearning-token-count", "version": 1, "brainId": brain_id,
        "requestId": request_id, "inputSha256": input_sha, "tokenizerFingerprint": fingerprint,
        "parameterChecksumBefore": before, "parameterChecksumAfter": after, "blocks": result,
        "removedTokens": total_before, "totalBeforeTokens": total_before, "totalAfterTokens": total_after,
        "countingBasis": "sum-native-encode-removed-text-no-special-tokens",
        "learningPerformed": False, "contextRetained": False}


def native_source_page(brain, params, *, cancelled=lambda: False):
    brain_id, request_id = _owner(brain, params, {"brainId", "requestId"}, {"beforeSequence", "limit"})
    limit = params.get("limit", 32)
    before = params.get("beforeSequence", (1 << 53) - 1)
    if type(limit) is not int or not 1 <= limit <= 128 or type(before) is not int or not 1 <= before <= (1 << 53) - 1:
        raise ValueError("native source paging needs exact nonnegative identities and a 1..128 row limit")
    _stop(cancelled)
    ledger = brain.conversation
    head = ledger.summary()
    query = ("SELECT e.sequence,e.entry_key,e.kind,e.payload_json,COALESCE(r.current_sha256,e.payload_sha256) "
        "FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key "
        "WHERE e.sequence<? AND COALESCE(r.suppressed,0)=0 ORDER BY e.sequence DESC LIMIT ?")
    size = ledger.connection.execute("SELECT COALESCE(SUM(length(CAST(payload_json AS BLOB))),0),COUNT(*) FROM (" + query + ")",
        (before, limit)).fetchone()
    signature = tuple(size)
    amount = 65536 + int(size[0]) * 12 + int(size[1]) * 4096
    with brain.resource_policy.reserve_ram(amount, "Exact native chat-source page; no truncation"):
        _stop(cancelled)
        if ledger.summary() != head or tuple(ledger.connection.execute(
                "SELECT COALESCE(SUM(length(CAST(payload_json AS BLOB))),0),COUNT(*) FROM (" + query + ")",
                (before, limit)).fetchone()) != signature:
            raise RuntimeError("native source page changed during admission")
        records = []
        rows = ledger.connection.execute(query, (before, limit)).fetchall()
        for sequence, key, kind, raw, checksum in reversed(rows):
            _stop(cancelled)
            if hashlib.sha256(raw.encode("utf-8")).hexdigest() != checksum:
                raise ValueError("native source page payload checksum mismatch")
            payload = json.loads(raw)
            if type(payload) is not dict:
                raise ValueError("native source page payload is not a typed record")
            text = payload.get("content") if kind == "message" else raw
            if type(text) is not str:
                raise ValueError("native message source has no exact content projection")
            item = {"store": "native-" + kind, "id": key, "sha256": checksum, "text": text,
                "sequence": sequence, "mode": "spans" if kind == "message" else "whole-record"}
            if type(payload.get("id")) is str:
                item["messageId" if kind == "message" else "recordId"] = payload["id"]
                item["logicalId"] = kind + ":" + payload["id"]
            else:
                item["logicalId"] = key
            turn = payload.get("turn_id", payload.get("turnId"))
            if type(turn) is str and turn: item["turnId"] = turn
            records.append(item)
        if ledger.summary() != head:
            raise RuntimeError("native source page changed before its receipt")
    replay = None
    if hasattr(brain, "replay"):
        with brain.replay._connect() as connection:
            row_bytes = int(connection.execute("SELECT COALESCE(MAX(length(payload)),0) FROM replay").fetchone()[0])
        with brain.resource_policy.reserve_ram(65536 + row_bytes * 64, "Bounded physical replay cutoff verification"):
            _stop(cancelled)
            replay = brain.replay.checkpoint()
    return {"format": "omni-native-unlearning-sources", "version": 1, "brainId": brain_id,
        "requestId": request_id, "head": {"sequence": head["headSequence"], "sha256": head["headSha256"]},
        "records": records, "nextBeforeSequence": min((row[0] for row in rows), default=None),
        **({"nativeReplay": {"maxSequence": replay["highWaterId"], "checkpointSha256": replay["contentSha256"], "count": replay["count"]}} if replay is not None else {})}


def prepare_native_source_cleanup(brain, params, *, cancelled=lambda: False):
    from .unlearning_fence import validate_selection, validate_cutoffs, canonical_sha256
    from .unlearning_ledger import prepare_redactions
    brain_id, request_id = _owner(brain, params, {"brainId", "requestId", "operationId", "selected", "cutoffs"})
    operation = _text(params["operationId"], "Unlearning operation", identifier=True)
    if type(params["selected"]) is not list: raise ValueError("native cleanup selections must be explicit")
    for row in params["selected"]:
        validate_selection(row)
        if not row["store"].startswith("native-"): raise ValueError("native cleanup cannot plan a host-owned record")
    validate_cutoffs(params["cutoffs"])
    _stop(cancelled)
    before = _checksum(brain)
    amount = 65536
    for row in params["selected"]:
        size = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?", (row["id"],)).fetchone()
        amount += 4096 + int(size[0] if size else 0) * 16
    with brain.resource_policy.reserve_ram(amount, "Exact native transcript replacement planning"):
        input_sha = canonical_sha256(params)
        plans = prepare_redactions(brain.conversation, params["selected"], cutoff=params["cutoffs"].get("nativeConversation"))
        selected = [plan["selection"] for plan in plans]
        plan_sha = canonical_sha256({"brainId": brain_id, "operationId": operation, "selected": selected, "cutoffs": params["cutoffs"]})
        if canonical_sha256(params) != input_sha: raise RuntimeError("native cleanup plan operands changed")
    after = _checksum(brain)
    if before != after: raise RuntimeError("native transcript planning changed learned parameters")
    _stop(cancelled)
    return {"format": "omni-native-unlearning-source-plan", "version": 1, "brainId": brain_id,
        "requestId": request_id, "operationId": operation, "inputSha256": input_sha, "planSha256": plan_sha,
        "selected": selected, "parameterChecksumBefore": before, "parameterChecksumAfter": after}


def apply_native_source_cleanup(brain, params, *, cancelled=lambda: False):
    from .basic_learning import basic_operation_scope
    from .ultra_app_activity import native_activity_scope
    from .persistence import read_json
    from .unlearning_fence import read_source_fence, marker_for, _sha
    from .unlearning_ledger import apply_redactions, assert_native_selections_applied, record_learning_exclusions
    from .unlearning_replay import validate_replay_cutoff
    brain_id, request_id = _owner(brain, params, {"brainId", "requestId", "fenceSha256"})
    fence = read_source_fence(brain_id, policy=brain.resource_policy, expected_file_sha256=_sha(params["fenceSha256"]))
    if fence is None or fence["state"] not in ("committing", "complete") or fence["chatConsent"] == "pending":
        raise RuntimeError("native transcript mutation needs its exact consented private source policy")
    cutoff = fence["cutoffs"].get("nativeReplay")
    if cutoff is None and len(brain.replay): raise RuntimeError("native old replay has no exact policy cutoff; no row was deleted")
    if cutoff is not None: validate_replay_cutoff(brain.replay, cutoff)
    messages = [row for row in fence["selected"] if row["store"] == "native-message"]
    conversation_cutoff = fence["cutoffs"].get("nativeConversation")
    if fence["chatConsent"] == "accepted" and messages and (conversation_cutoff is None or "suffixStartSequence" not in conversation_cutoff):
        raise RuntimeError("native mirror cleanup needs the exact complete deletion-request suffix")
    if fence["chatConsent"] == "accepted":
        from .unlearning_fence import canonical_sha256
        for row in fence["selected"]:
            if not row["store"].startswith("native-") or "replacementSha256" in row or row.get("eligibilityOnly"): continue
            retained = brain.conversation.connection.execute("SELECT retained FROM unlearning_learning_exclusions WHERE selection_sha256=?",
                (canonical_sha256(row),)).fetchone()
            if retained is None or retained[0] != 1:
                raise RuntimeError("new consented native cleanup lacks its approved replacement hash")
    _stop(cancelled)
    before = _checksum(brain)
    marker = marker_for(fence)
    changed = suppressed = pending_removed = 0
    def receipt():
        after = _checksum(brain)
        if before != after: raise RuntimeError("native source cleanup changed learned parameters")
        return {"format": "omni-native-unlearning-source-cleanup", "version": 1, "brainId": brain_id,
            "requestId": request_id, **marker, "parameterChecksumBefore": before, "parameterChecksumAfter": after,
            "redactedRecords": changed, "suppressedRecords": suppressed, "pendingLearningRemoved": pending_removed,
            "oldReplayIneligible": cutoff["count"] if cutoff else 0, "physicalReplayRowsPreserved": len(brain.replay),
            "unknownReplayState": fence["unknownReplayState"], "committed": True}
    if (getattr(brain, "unlearningSourceFence", None) == marker
            and read_json(brain.engine_path / "brain.json").get("unlearningSourceFence") == marker):
        assert_native_selections_applied(brain.conversation, fence["selected"])
        return receipt()
    payload_bytes = 0
    for row in fence["selected"]:
        if row["store"].startswith("native-"):
            size = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?", (row["id"],)).fetchone()
            payload_bytes += int(size[0] if size else 0)
    admission = 131072 + payload_bytes * 20 + len(fence["selected"]) * 8192 + len(brain.pending_chat_slow_learning) * 4096
    with brain.resource_policy.reserve_ram(admission, "Exact native source cleanup and queue projection"), \
            native_activity_scope(brain), basic_operation_scope(brain):
        record_learning_exclusions(brain.conversation, fence["selected"], revision=fence["revision"], retained=fence["chatConsent"] == "declined")
        approved = [row for row in fence["selected"] if row["store"].startswith("native-") and "replacementSha256" in row]
        if approved:
            result = apply_redactions(brain.conversation, approved, revision=fence["revision"], cutoff=conversation_cutoff)
            changed, suppressed = result["redactedRecords"], result["suppressedRecords"]
        selected_ids = {row["logicalId"] for row in fence["selected"]}
        selected_ids.update(row["id"] for row in fence["selected"])
        selected_turns = {row["turnId"] for row in fence["selected"] if "turnId" in row}
        blocked_hashes = {row[0] for row in brain.conversation.connection.execute(
            "SELECT source_text_sha256 FROM unlearning_learning_exclusions WHERE source_text_sha256 IS NOT NULL")}
        def excluded(row):
            return ("message:" + str(row.get("humanMessageId", "")) in selected_ids
                or "message:" + str(row.get("brainMessageId", "")) in selected_ids
                or "trace:" + str(row.get("traceId", "")) in selected_ids
                or row.get("inputSha256") in blocked_hashes or row.get("turnId") in selected_turns)
        prior = len(brain.pending_chat_slow_learning)
        brain.pending_chat_slow_learning = [row for row in brain.pending_chat_slow_learning if not excluded(row)]
        pending_removed = prior - len(brain.pending_chat_slow_learning)
        connected = getattr(brain, "connected_executions", None)
        if isinstance(connected, dict) and isinstance(connected.get("entries"), list):
            brain.connected_executions = {**connected, "entries": [row for row in connected["entries"]
                if row.get("rootTurnId") not in selected_turns and row.get("originalTurnId") not in selected_turns
                and "message:" + str(row.get("rootHumanMessageId", "")) not in selected_ids]}
        forbidden_hashes = {row["sha256"] for row in fence["selected"]}
        if isinstance(getattr(brain, "connected_pending_ingestions", None), list):
            brain.connected_pending_ingestions = [row for row in brain.connected_pending_ingestions
                if row.get("contentHash") not in forbidden_hashes
                and row.get("checkpoint", {}).get("contentHash") not in forbidden_hashes]
        brain.ingestion_checkpoints = {key: row for key, row in brain.ingestion_checkpoints.items()
            if row.get("contentHash") not in forbidden_hashes}
        if fence["chatConsent"] == "accepted":
            brain.accepted_chat_inputs = [row for row in brain.accepted_chat_inputs if not excluded(row)]
            brain.completed_chat_turns = [row for row in brain.completed_chat_turns if not excluded(row)]
            brain.messages = brain.conversation.recent_payloads("message", max(32, min(1000, int(brain.config.max_seq_len))))
            brain.traces = brain.conversation.recent_payloads("trace", min(200, max(32, int(brain.config.max_seq_len))))
            if hasattr(brain, "ultra_replay_wave"): brain.ultra_replay_wave = None
        current = read_source_fence(brain_id, policy=brain.resource_policy)
        if current is None or marker_for(current) != marker:
            raise RuntimeError("private source policy changed before canonical native publication")
        brain.unlearningSourceFence = marker
        clear = brain.start_fresh_attention(request_id)
        if not clear.get("committed") or clear.get("pagedCleanupPending"):
            raise RuntimeError("native source cleanup did not finish its canonical attention checkpoint")
    persisted = read_json(brain.engine_path / "brain.json")
    if persisted.get("unlearningSourceFence") != marker:
        raise RuntimeError("native source exclusion marker is not atomically committed")
    assert_native_selections_applied(brain.conversation, fence["selected"])
    return receipt()


__all__ = ["count_removed_tokens", "native_source_page", "tokenizer_fingerprint", "prepare_native_source_cleanup", "apply_native_source_cleanup"]
