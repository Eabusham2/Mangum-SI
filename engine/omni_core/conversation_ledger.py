"""Append-only, hash-chained paging for neural messages, actions, and traces."""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


ZERO_HASH = "0" * 64


class NeuralConversationLedger:
    FORMAT = "omni-neural-conversation-ledger"
    VERSION = 1

    def __init__(self, path: Path, brain_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.brain_id = str(brain_id)
        self.connection = sqlite3.connect(str(self.path))
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta(
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entries(
              sequence INTEGER PRIMARY KEY,
              entry_key TEXT NOT NULL UNIQUE,
              kind TEXT NOT NULL CHECK(kind IN ('message','action','trace')),
              created_at TEXT NOT NULL,
              attention_epoch INTEGER NOT NULL,
              payload_json TEXT NOT NULL,
              payload_sha256 TEXT NOT NULL,
              previous_sha256 TEXT NOT NULL,
              row_sha256 TEXT NOT NULL UNIQUE
            );
            CREATE INDEX IF NOT EXISTS entries_kind_sequence
              ON entries(kind, sequence DESC);
            CREATE INDEX IF NOT EXISTS entries_epoch_sequence
              ON entries(attention_epoch, sequence DESC);
            """
        )
        from .unlearning_ledger import initialize_redactions
        initialize_redactions(self.connection)
        stored = self.connection.execute(
            "SELECT value FROM meta WHERE key='brain_id'"
        ).fetchone()
        if stored is not None and str(stored[0]) != self.brain_id:
            raise ValueError("neural conversation ledger belongs to another brain")
        self.connection.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES('brain_id',?)",
            (self.brain_id,),
        )
        self.connection.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES('format',?)",
            (self.FORMAT,),
        )
        self.connection.commit()

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def _payload_sha(cls, value: Mapping[str, Any]) -> str:
        return hashlib.sha256(cls._canonical(value).encode("utf-8")).hexdigest()

    @classmethod
    def _row_sha(cls, row: Mapping[str, Any]) -> str:
        body = {
            "sequence": int(row["sequence"]),
            "entryKey": str(row["entry_key"]),
            "kind": str(row["kind"]),
            "createdAt": str(row["created_at"]),
            "attentionEpoch": int(row["attention_epoch"]),
            "payloadSha256": str(row["payload_sha256"]),
            "previousSha256": str(row["previous_sha256"]),
        }
        return hashlib.sha256(cls._canonical(body).encode("utf-8")).hexdigest()

    @staticmethod
    def _key(kind: str, value: Mapping[str, Any]) -> str:
        identifier = str(value.get("id", "")).strip()
        if not identifier:
            identifier = hashlib.sha256(
                NeuralConversationLedger._canonical(value).encode("utf-8")
            ).hexdigest()
        if kind == "action":
            return "action:%s:%s:%s" % (
                identifier,
                str(value.get("state", "unknown")),
                str(value.get("updatedAt", value.get("updated_at", ""))),
            )
        return "%s:%s" % (kind, identifier)

    def append(self, kind: str, values: Iterable[Mapping[str, Any]]) -> None:
        if kind not in {"message", "action", "trace"}:
            raise ValueError("unsupported neural conversation ledger kind")
        self._append_rows(((kind, value) for value in values))

    def append_idle_speech_pair(self, message, trace, *, require_current):
        """Put one private spontaneous message and its receipt in one SQLite commit."""
        if self.connection.in_transaction or not callable(require_current):
            raise ValueError("idle speech requires its own exact conversation write boundary")
        self._append_rows((("message", message), ("trace", trace)), require_new=True, require_current=require_current)

    def append_idle_tool_trace(self, trace, *, require_current):
        """A selected tool trace is a once-only proposal, never an execution."""
        if self.connection.in_transaction or not callable(require_current):
            raise ValueError("idle tool needs its exact private conversation write boundary")
        self._append_rows((("trace", trace),), require_new=True, require_current=require_current)

    def _append_rows(self, rows, *, require_new=False, require_current=None):
        last = self.connection.execute(
            "SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        sequence = int(last[0]) if last else 0
        previous = str(last[1]) if last else ZERO_HASH
        with self.connection:
            for kind, raw in rows:
                value = dict(raw)
                key = self._key(kind, value)
                payload_json = self._canonical(value)
                payload_sha256 = hashlib.sha256(
                    payload_json.encode("utf-8")
                ).hexdigest()
                from .unlearning_fence import read_source_fence
                fence = read_source_fence(self.brain_id)
                if fence is not None:
                    logical = kind + ":" + str(value.get("id", ""))
                    excluded = next((row for row in reversed(fence["selected"])
                        if row["store"] == "native-" + kind and row["logicalId"] == logical), None)
                    if excluded is not None and payload_sha256 != excluded.get("replacementSha256"):
                        if require_new:
                            raise ValueError("idle speech cannot append an excluded native source")
                        continue
                    turn = value.get("turn_id", value.get("turnId"))
                    if turn and any(row.get("turnId") == turn for row in fence["selected"]) and (
                            excluded is None or payload_sha256 != excluded.get("replacementSha256")):
                        if require_new:
                            raise ValueError("idle speech cannot append an excluded native turn")
                        continue
                content = value.get("content")
                if kind == "message" and type(content) is str and self.connection.execute(
                        "SELECT 1 FROM unlearning_learning_exclusions WHERE source_text_sha256=? LIMIT 1",
                        (hashlib.sha256(content.encode("utf-8")).hexdigest(),)).fetchone() is not None:
                    if require_new:
                        raise ValueError("idle speech cannot append excluded text")
                    continue
                existing = self.connection.execute(
                    "SELECT e.payload_sha256,r.current_sha256 FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key WHERE e.entry_key=?",
                    (key,),
                ).fetchone()
                if existing is not None:
                    if require_new or payload_sha256 not in {str(existing[0]), str(existing[1])}:
                        raise ValueError("neural conversation idempotency conflict")
                    continue
                sequence += 1
                epoch = value.get("attention_epoch", value.get("attentionEpoch", 0))
                if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                    raise ValueError("neural conversation attention epoch is invalid")
                created_at = str(value.get("created_at", value.get("createdAt", "")))
                row = {
                    "sequence": sequence,
                    "entry_key": key,
                    "kind": kind,
                    "created_at": created_at,
                    "attention_epoch": epoch,
                    "payload_sha256": payload_sha256,
                    "previous_sha256": previous,
                }
                digest = self._row_sha(row)
                self.connection.execute(
                    """INSERT INTO entries(
                      sequence,entry_key,kind,created_at,attention_epoch,
                      payload_json,payload_sha256,previous_sha256,row_sha256
                    ) VALUES(?,?,?,?,?,?,?,?,?)""",
                    (
                        sequence,
                        key,
                        kind,
                        created_at,
                        epoch,
                        payload_json,
                        payload_sha256,
                        previous,
                        digest,
                    ),
                )
                previous = digest
            if require_current is not None:
                require_current()

    def backfill(
        self,
        messages: Sequence[Mapping[str, Any]],
        traces: Sequence[Mapping[str, Any]],
        actions: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        combined = [
            ("message", index, value)
            for index, value in enumerate(messages)
        ] + [
            ("trace", len(messages) + index, value)
            for index, value in enumerate(traces)
        ] + [
            ("action", len(messages) + len(traces) + index, value)
            for index, value in enumerate(actions)
        ]
        combined.sort(
            key=lambda item: (
                str(item[2].get("created_at", item[2].get("createdAt", ""))),
                item[1],
            )
        )
        for kind, _index, value in combined:
            self.append(kind, [value])

    def counts(self, attention_epoch: Optional[int] = None) -> Dict[str, int]:
        """Return authoritative ledger counts, optionally for one attention epoch."""

        clause = "" if attention_epoch is None else " WHERE attention_epoch=?"
        arguments: tuple[Any, ...] = (
            () if attention_epoch is None else (int(attention_epoch),)
        )
        values = self.connection.execute(
            """SELECT COUNT(*),
              SUM(CASE WHEN kind='message' THEN 1 ELSE 0 END),
              SUM(CASE WHEN kind='action' THEN 1 ELSE 0 END),
              SUM(CASE WHEN kind='trace' THEN 1 ELSE 0 END)
              FROM entries%s""" % clause,
            arguments,
        ).fetchone()
        return {
            "totalEntries": int(values[0] or 0),
            "messageCount": int(values[1] or 0),
            "actionCount": int(values[2] or 0),
            "traceCount": int(values[3] or 0),
        }

    def summary(self) -> Dict[str, Any]:
        counts = self.counts()
        maximum_epoch = self.connection.execute(
            "SELECT MAX(attention_epoch) FROM entries"
        ).fetchone()
        head = self.connection.execute(
            "SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        return {
            "format": self.FORMAT,
            "formatVersion": self.VERSION,
            **counts,
            "attentionEpoch": int(maximum_epoch[0] or 0),
            "headSequence": int(head[0]) if head else 0,
            "headSha256": str(head[1]) if head else ZERO_HASH,
        }

    def page(
        self,
        *,
        before_sequence: Optional[int] = None,
        limit: int = 100,
        kinds: Sequence[str] = ("message", "action", "trace"),
        attention_epoch: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        selected = tuple(kind for kind in kinds if kind in {"message", "action", "trace"})
        if not selected:
            return []
        bounded = max(1, min(1000, int(limit)))
        before = int(before_sequence) if before_sequence is not None else (1 << 63) - 1
        placeholders = ",".join("?" for _ in selected)
        arguments: List[Any] = [before, *selected]
        epoch_clause = ""
        if attention_epoch is not None:
            epoch_clause = " AND attention_epoch=?"
            arguments.append(int(attention_epoch))
        arguments.append(bounded)
        rows = self.connection.execute(
            "SELECT e.sequence,e.kind,e.payload_json,COALESCE(r.current_sha256,e.payload_sha256),e.row_sha256 "
            "FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key "
            "WHERE e.sequence<? AND kind IN (%s)%s AND COALESCE(r.suppressed,0)=0 "
            "ORDER BY e.sequence DESC LIMIT ?" % (placeholders, epoch_clause),
            arguments,
        ).fetchall()
        output = []
        for sequence, kind, payload_json, payload_sha256, row_sha256 in reversed(rows):
            if hashlib.sha256(str(payload_json).encode("utf-8")).hexdigest() != payload_sha256:
                raise ValueError("neural conversation payload checksum failed")
            output.append(
                {
                    "sequence": int(sequence),
                    "kind": str(kind),
                    "payload": json.loads(str(payload_json)),
                    "payloadSha256": str(payload_sha256),
                    "rowSha256": str(row_sha256),
                }
            )
        return output

    def recent_payloads(
        self, kind: str, limit: int, attention_epoch: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        return [
            dict(entry["payload"])
            for entry in self.page(
                limit=limit,
                kinds=(kind,),
                attention_epoch=attention_epoch,
            )
        ]

    def payload_by_id(self, kind: str, identifier: str, *, learning: bool = False) -> Optional[Dict[str, Any]]:
        key = "%s:%s" % (kind, str(identifier))
        if learning and self.connection.execute("SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=? LIMIT 1", (key,)).fetchone():
            return None
        row = self.connection.execute(
            "SELECT e.payload_json,COALESCE(r.current_sha256,e.payload_sha256) FROM entries e "
            "LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key WHERE e.entry_key=? AND COALESCE(r.suppressed,0)=0",
            (key,),
        ).fetchone()
        if row is None:
            return None
        payload_json, payload_sha256 = str(row[0]), str(row[1])
        if hashlib.sha256(payload_json.encode("utf-8")).hexdigest() != payload_sha256:
            raise ValueError("neural conversation payload checksum failed")
        value = json.loads(payload_json)
        return dict(value) if isinstance(value, dict) else None

    def entry_reference(self, kind: str, identifier: str) -> Optional[Dict[str, Any]]:
        """Authenticate one source address without materializing its payload.

        This is a reference to an observed ledger entry, not proof that claims
        in its text are true. Full chain validation remains the ledger's load
        boundary; this validates the selected row and its current payload hash.
        """
        if kind not in {"message", "trace"} or type(identifier) is not str or not identifier:
            raise ValueError("neural conversation source address is invalid")
        if self.connection.execute("SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=? LIMIT 1", (kind + ":" + identifier,)).fetchone() is not None:
            # A deleted OR explicitly ineligible source cannot mint another
            # exact causal learning grant. Visible kept fragments stay readable.
            return None
        row = self.connection.execute(
            "SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_sha256,previous_sha256,row_sha256 "
            "FROM entries WHERE entry_key=?", (kind + ":" + identifier,)).fetchone()
        if row is None:
            return None
        record = dict(zip(("sequence", "entry_key", "kind", "created_at", "attention_epoch",
            "payload_sha256", "previous_sha256"), row[:7]))
        if self._row_sha(record) != row[7]:
            raise ValueError("neural conversation source row checksum failed")
        return {"sequence": int(row[0]), "sourceRef": str(row[1]),
            "sourceDigest": str(row[5]), "rowDigest": str(row[7]),
            "attentionEpoch": int(row[4]), "recordedAt": str(row[3])}

    def truncate_after_head(self, sequence: int, head_sha256: str) -> int:
        """Drop only rows appended after a verified pre-turn ledger head.

        The caller must first establish that the failed chat turn has no
        committed brain.json receipt. Its captured head preserves all earlier
        messages, traces, and host action rows even when brain.json's older
        summary legitimately lags standalone action events.
        """

        sequence = int(sequence)
        if sequence < 0:
            raise ValueError("conversation rollback head is invalid")
        expected_sha = str(head_sha256)
        if sequence == 0:
            if expected_sha != ZERO_HASH:
                raise ValueError("conversation rollback head hash is invalid")
        else:
            saved = self.connection.execute(
                "SELECT row_sha256 FROM entries WHERE sequence=?", (sequence,)
            ).fetchone()
            if saved is None or str(saved[0]) != expected_sha:
                raise ValueError("conversation rollback head does not match")
        current = self.connection.execute(
            "SELECT COALESCE(MAX(sequence), 0) FROM entries"
        ).fetchone()
        current_sequence = int(current[0] or 0)
        if current_sequence < sequence:
            raise ValueError("conversation rollback head is ahead of the ledger")
        with self.connection:
            self.connection.execute(
                "DELETE FROM entries WHERE sequence>?", (sequence,)
            )
        return current_sequence - sequence

    def integrity(self) -> Dict[str, Any]:
        previous = ZERO_HASH
        expected = 1
        for row in self.connection.execute(
            """SELECT e.sequence,e.entry_key,e.kind,e.created_at,e.attention_epoch,
              e.payload_json,e.payload_sha256,e.previous_sha256,e.row_sha256,
              COALESCE(r.current_sha256,e.payload_sha256)
              FROM entries e LEFT JOIN unlearning_redactions r ON r.entry_key=e.entry_key ORDER BY e.sequence"""
        ):
            record = {
                "sequence": int(row[0]),
                "entry_key": str(row[1]),
                "kind": str(row[2]),
                "created_at": str(row[3]),
                "attention_epoch": int(row[4]),
                "payload_sha256": str(row[6]),
                "previous_sha256": str(row[7]),
            }
            if (
                record["sequence"] != expected
                or record["previous_sha256"] != previous
                or hashlib.sha256(str(row[5]).encode("utf-8")).hexdigest()
                != str(row[9])
                or self._row_sha(record) != str(row[8])
            ):
                raise ValueError("neural conversation ledger integrity failed")
            previous = str(row[8])
            expected += 1
        return self.summary()

    def close(self) -> None:
        self.connection.close()
