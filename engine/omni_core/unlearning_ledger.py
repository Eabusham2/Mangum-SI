"""Exact native transcript redactions retaining opaque chain/source hashes.

Removed text is not retained in these tables. The old payload digest remains
part of the existing hash chain; the replacement digest is separately bound
to an installation-private approved source selection.
"""
import hashlib
import json
import sqlite3
from types import SimpleNamespace

from .unlearning_fence import canonical_sha256, validate_selection


PLACEHOLDER = "{cleaned by user request}"
_MESSAGE_FIELDS = ("id", "role", "turn_id", "turnId", "attention_epoch", "attentionEpoch", "created_at", "createdAt", "status")


def initialize_redactions(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS unlearning_redactions(
          entry_key TEXT PRIMARY KEY,current_sha256 TEXT NOT NULL,suppressed INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS unlearning_selections(
          selection_sha256 TEXT PRIMARY KEY,entry_key TEXT NOT NULL,source_sha256 TEXT NOT NULL,
          replacement_sha256 TEXT NOT NULL,source_text_sha256 TEXT,revision INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS unlearning_learning_exclusions(
          selection_sha256 TEXT PRIMARY KEY,entry_key TEXT NOT NULL,source_sha256 TEXT NOT NULL,
          source_text_sha256 TEXT,revision INTEGER NOT NULL,retained INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS unlearning_exclusion_text ON unlearning_learning_exclusions(source_text_sha256)
          WHERE source_text_sha256 IS NOT NULL;
    """)
    if "retained" not in {row[1] for row in connection.execute("PRAGMA table_info(unlearning_learning_exclusions)")}:
        connection.execute("ALTER TABLE unlearning_learning_exclusions ADD COLUMN retained INTEGER NOT NULL DEFAULT 0")


def _raw(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(text): return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _native(selected): return [row for row in selected if row["store"].startswith("native-")]


def record_learning_exclusions(ledger, selected, *, revision, retained=False):
    """Keep chat visible when consent is declined, but never replay its source."""
    pending = []
    for selection in _native(selected):
        key = canonical_sha256(selection)
        if ledger.connection.execute("SELECT 1 FROM unlearning_learning_exclusions WHERE selection_sha256=?", (key,)).fetchone(): continue
        old = ledger.connection.execute("SELECT source_text_sha256 FROM unlearning_selections WHERE selection_sha256=?", (key,)).fetchone()
        if old is not None:
            pending.append((key, selection["id"], selection["sha256"], old[0], revision, int(retained))); continue
        row = ledger.connection.execute("SELECT e.kind,e.payload_json,COALESCE(r.current_sha256,e.payload_sha256) FROM entries e "
            "LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key WHERE e.entry_key=?", (selection["id"],)).fetchone()
        if row is None or "native-" + row[0] != selection["store"] or row[2] != selection["sha256"] or _digest(row[1]) != row[2]:
            raise RuntimeError("native learning exclusion lost its exact selected source")
        payload = json.loads(row[1])
        logical = row[0] + ":" + str(payload["id"]) if type(payload.get("id")) is str else selection["id"]
        if logical != selection["logicalId"] or "turnId" in selection and selection["turnId"] != payload.get("turn_id", payload.get("turnId")):
            raise RuntimeError("native learning exclusion changed its actual logical/turn owner")
        text_sha = _digest(payload["content"]) if row[0] == "message" and type(payload.get("content")) is str else None
        pending.append((key, selection["id"], selection["sha256"], text_sha, revision, int(retained or selection.get("eligibilityOnly", False))))
    with ledger.connection:
        ledger.connection.executemany("INSERT INTO unlearning_learning_exclusions VALUES(?,?,?,?,?,?)", pending)


def prepare_redactions(ledger, selected, *, cutoff=None):
    for row in selected: validate_selection(row)
    if cutoff is not None:
        head = ledger.summary()
        if head["headSequence"] != cutoff["headSequence"] or head["headSha256"] != cutoff["headSha256"]:
            raise RuntimeError("native transcript cutoff changed before exact cleanup planning")
    plans, groups, current_sources = [], {}, set()
    for selection in _native(selected):
        if selection.get("eligibilityOnly") and ledger.connection.execute(
                "SELECT 1 FROM unlearning_learning_exclusions WHERE selection_sha256=?", (canonical_sha256(selection),)).fetchone():
            plans.append({"selection": dict(selection), "applied": True}); continue
        proof = ledger.connection.execute("SELECT replacement_sha256 FROM unlearning_selections WHERE selection_sha256=?",
            (canonical_sha256(selection),)).fetchone()
        if proof is not None:
            if selection.get("replacementSha256") != proof[0]: raise RuntimeError("native prior cleanup proof differs from its approved replacement")
            plans.append({"selection": dict(selection), "applied": True})
            continue
        source_key = selection["id"], selection["sha256"]
        if source_key in current_sources:
            raise ValueError("native cleanup must merge overlapping source/suffix plans before preparation")
        current_sources.add(source_key)
        row = ledger.connection.execute("SELECT e.kind,e.payload_json,COALESCE(r.current_sha256,e.payload_sha256),e.sequence "
            "FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key WHERE e.entry_key=?", (selection["id"],)).fetchone()
        if row is None or "native-" + row[0] != selection["store"] or _digest(row[1]) != row[2] or row[2] != selection["sha256"]:
            raise RuntimeError("native cleanup source differs from its exact selected identity/hash")
        payload = json.loads(row[1])
        if type(payload) is not dict: raise ValueError("native transcript source is not a typed payload")
        logical = row[0] + ":" + str(payload["id"]) if type(payload.get("id")) is str else selection["id"]
        if logical != selection["logicalId"]: raise ValueError("native cleanup logical identity changed")
        source_text_sha, turn_id = None, payload.get("turn_id", payload.get("turnId"))
        if "turnId" in selection and selection["turnId"] != turn_id:
            raise ValueError("native cleanup cannot claim a different originating turn")
        if selection.get("eligibilityOnly"):
            plans.append({"selection": dict(selection), "applied": False, "eligibilityOnly": True,
                "whole": False, "sequence": row[3]})
            continue
        if row[0] == "message":
            text = payload.get("content")
            if type(text) is not str or any(0xD800 <= ord(c) <= 0xDFFF for c in text): raise ValueError("native message has invalid Unicode content")
            source_text_sha = _digest(text)
            spans = selection.get("spans", ())
            if not spans and (text or not selection.get("suppress")):
                raise ValueError("native message deletion needs exact codepoint spans")
            pieces, previous, covered, markers = [], 0, 0, 0
            for span in spans:
                start, end = span["start"], span["end"]
                if end > len(text) or _digest(text[start:end]) != span["textSha256"]:
                    raise RuntimeError("native removed substring differs from its exact span hash")
                pieces.append(text[previous:start])
                if span.get("placeholder", True): pieces.append(PLACEHOLDER); markers += 1
                covered += end - start; previous = end
            pieces.append(text[previous:])
            hidden = bool(selection.get("suppress") or covered == len(text) and markers == 0)
            if hidden:
                if covered != len(text) or markers: raise ValueError("native suppressed message must be wholly removed without another marker")
                payload = {key: payload[key] for key in _MESSAGE_FIELDS if key in payload}
                payload["content"] = ""
            else:
                # Derived self-reports, raw input proofs and media/artifact
                # links can repeat removed text outside content. Keep only
                # the stable presentation identity/time/turn envelope; do not
                # delete or rewrite the underlying original source files.
                payload = {key: payload[key] for key in _MESSAGE_FIELDS if key in payload}
                payload["content"] = "".join(pieces)
            group = selection.get("collapseGroupId")
            if group: groups[group] = groups.get(group, 0) + markers
            whole = covered == len(text)
        else:
            if selection.get("spans") or not selection.get("suppress"): raise ValueError("native nonmessage cleanup is whole-record suppression only")
            payload = {key: payload[key] for key in ("id", "turn_id", "turnId", "attention_epoch", "created_at", "createdAt") if key in payload}
            payload["unlearning_placeholder"] = PLACEHOLDER
            whole = True
            hidden = True
        replacement = _raw(payload); replacement_sha = _digest(replacement)
        if "replacementSha256" in selection and selection["replacementSha256"] != replacement_sha:
            raise RuntimeError("native sanitized payload differs from its approved replacement hash")
        approved = {**selection, "replacementSha256": replacement_sha}
        plans.append({"selection": approved, "applied": False, "before": row[1], "after": replacement,
            "sourceTextSha256": source_text_sha, "turnId": turn_id, "sequence": row[3], "whole": whole, "suppressed": hidden})
    if any(count != 1 for count in groups.values()): raise ValueError("each native removed block must have exactly one literal placeholder")
    if cutoff is not None and "suffixStartSequence" in cutoff:
        selected_ids = {plan["selection"]["id"]: plan for plan in plans}
        for sequence, key in ledger.connection.execute("SELECT sequence,entry_key FROM entries WHERE sequence>=? AND sequence<=?",
                (cutoff["suffixStartSequence"], cutoff["headSequence"])):
            plan = selected_ids.get(key)
            if plan is None or not plan.get("applied") and not plan["whole"]:
                raise RuntimeError("native cleanup does not cover the complete deletion-request suffix")
    return plans


def apply_redactions(ledger, selected, *, revision, cutoff=None):
    plans = prepare_redactions(ledger, selected, cutoff=cutoff)
    if any("replacementSha256" not in row for row in _native(selected)):
        raise ValueError("native mutation requires every exact replacement hash in private policy")
    record_learning_exclusions(ledger, selected, revision=revision)
    if ledger.connection.in_transaction: raise RuntimeError("native cleanup cannot join an unfinished conversation transaction")
    secure = ledger.connection.execute("PRAGMA secure_delete").fetchone()[0]
    ledger.connection.execute("PRAGMA secure_delete=ON")
    changed = suppressed = 0
    try:
        with ledger.connection:
            for plan in plans:
                if plan["applied"]: continue
                selection = plan["selection"]
                cursor = ledger.connection.execute("UPDATE entries SET payload_json=? WHERE entry_key=? AND payload_json=?",
                    (plan["after"], selection["id"], plan["before"]))
                if cursor.rowcount != 1: raise RuntimeError("native transcript changed before its exact source CAS")
                hidden = int(plan["suppressed"])
                ledger.connection.execute("INSERT OR REPLACE INTO unlearning_redactions VALUES(?,?,?)",
                    (selection["id"], selection["replacementSha256"], hidden))
                ledger.connection.execute("INSERT INTO unlearning_selections VALUES(?,?,?,?,?,?)", (
                    canonical_sha256(selection), selection["id"], selection["sha256"], selection["replacementSha256"],
                    plan["sourceTextSha256"], revision))
                changed += 1; suppressed += hidden
        ledger.integrity()
    finally: ledger.connection.execute("PRAGMA secure_delete=" + ("ON" if secure else "OFF"))
    return {"redactedRecords": changed, "suppressedRecords": suppressed, "plans": plans}


def assert_native_selections_applied(ledger, selected):
    latest = {}
    for selection in _native(selected):
        exclusion = ledger.connection.execute("SELECT retained FROM unlearning_learning_exclusions WHERE selection_sha256=?",
                (canonical_sha256(selection),)).fetchone()
        if exclusion is None:
            raise RuntimeError("native transcript predates its exact learning-source exclusion")
        if "replacementSha256" not in selection:
            if exclusion[0] != 1: raise RuntimeError("native transcript has no approved redaction or explicit retained-chat exclusion")
            continue
        proof = ledger.connection.execute("SELECT replacement_sha256 FROM unlearning_selections WHERE selection_sha256=?",
            (canonical_sha256(selection),)).fetchone()
        if proof is None or proof[0] != selection["replacementSha256"]:
            raise RuntimeError("native transcript predates its installation-private cleanup proof")
        latest[selection["id"]] = selection
    for key, selection in latest.items():
        row = ledger.connection.execute("SELECT e.payload_json,r.current_sha256 FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key WHERE e.entry_key=?", (key,)).fetchone()
        if row is None or row[1] != selection["replacementSha256"] or _digest(row[0]) != row[1]:
            raise RuntimeError("native transcript restored an excluded source or changed its approved replacement")


def assert_persisted_native_selections_applied(path, selected):
    if not _native(selected): return
    if not path.is_file() or path.is_symlink(): raise RuntimeError("native transcript cleanup proof is missing")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        try: assert_native_selections_applied(SimpleNamespace(connection=connection), selected)
        except sqlite3.Error as error: raise RuntimeError("native transcript predates private source exclusions") from error


__all__ = ["PLACEHOLDER", "initialize_redactions", "prepare_redactions", "apply_redactions",
    "record_learning_exclusions", "assert_native_selections_applied", "assert_persisted_native_selections_applied"]
