"""Eligible replay reads without changing the canonical physical sequence.

Old untraceable rows remain in their original SQLite/MSS checkpoints. A
policy-bound floor excludes them only from learning; newer rows keep their
normal native decode/geometry path. Rollback lengths and integrity counts must
continue to use the actual DurableReplayBuffer, never this view.
"""
from collections.abc import Mapping, Sequence
from contextlib import closing, nullcontext
import hashlib
import sqlite3

_MAX_TEXT_WINDOWS = 1_000_000
_MAX_TEXT_HASH_BYTES = 64 * 1024 * 1024


class LiteralSpanScanLimit(RuntimeError):
    """The exact-span scan cannot prove eligibility inside its work budget."""


class FeedbackSourceExcluded(RuntimeError):
    """A feedback cue was refused before any learned-state update."""


def literal_span_matcher(brain, fence, *, cancelled=None, require_complete=False):
    """Return a bounded check of persisted text against its exact span hashes."""
    if fence is None:
        return None
    spans = {}
    for row in fence["selected"]:
        for span in row.get("spans", ()):
            spans.setdefault(span["end"] - span["start"], set()).add(span["textSha256"])
    if not spans:
        return None
    reserve = getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)

    def stop():
        if cancelled is not None and cancelled():
            raise InterruptedError("automatic learning stopped during its forgetting scan")

    def allows(text):
        eligible_sizes = [width for width in spans if width <= len(text)]
        if not eligible_sizes:
            return True
        # UTF-8 bytes per codepoint never exceed four. Use the cheap exact
        # ASCII case so ordinary notes do not pay a fourfold work estimate.
        maximum_bytes = 1 if text.isascii() else 4
        windows = work = 0
        for width in eligible_sizes:
            count = len(text) - width + 1
            windows += count
            work += count * width * maximum_bytes
            if windows > _MAX_TEXT_WINDOWS or work > _MAX_TEXT_HASH_BYTES:
                if require_complete:
                    raise LiteralSpanScanLimit("literal forgetting scan exceeds its bounded work")
                return False
        with reserve(4096 + 8 * max(eligible_sizes), "One forgetting source span comparison") if callable(reserve) else nullcontext():
            for width in eligible_sizes:
                digests = spans[width]
                for start in range(len(text) - width + 1):
                    if start % 64 == 0:
                        stop()
                    if hashlib.sha256(text[start:start + width].encode("utf-8")).hexdigest() in digests:
                        return False
        return True

    return allows


def admit_feedback_source(brain, text, cue, *, message_id, trace_id, cancelled=None):
    """Apply forgetting to visible retained replies and their actual feedback cue."""
    from .unlearning_fence import require_brain_source_fence, source_blocked

    fence = require_brain_source_fence(brain)

    def require_current():
        if require_brain_source_fence(brain) != fence:
            raise RuntimeError("Feedback source exclusions changed before the neural update was published")

    if fence is None:
        return require_current

    def refused():
        raise FeedbackSourceExcluded("Feedback cannot learn from an excluded or unverified source")

    logical_ids = tuple(kind + ":" + identifier for kind, identifier in (("message", message_id), ("trace", trace_id)) if identifier)
    reserve = getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)
    variants = (text,) if text == cue else (text, cue)
    with reserve(4096 + 4 * max(map(len, variants)), "Feedback exact source text") if callable(reserve) else nullcontext():
        digests = tuple(hashlib.sha256(value.encode("utf-8")).hexdigest() for value in variants)
        if source_blocked(brain, logical_ids=logical_ids, hashes=digests):
            refused()
        allows = literal_span_matcher(brain, fence, cancelled=cancelled)
        if allows is not None and any(not allows(value) for value in variants):
            refused()

    # Main supplies the displayed text. When its message has a native home,
    # also bind the vote to the actual retained turn, not a caller's alias.
    ledger = getattr(brain, "conversation", None)
    if ledger is not None and message_id:
        extent = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
            ("message:" + message_id,)).fetchone()
        if extent is not None:
            with reserve(65536 + 16 * extent[0], "Feedback exact native source") if callable(reserve) else nullcontext():
                row = ledger.payload_by_id("message", message_id, learning=True)
                if row is None or row.get("role") != "brain" or row.get("content") != text:
                    refused()
                turn = row.get("turn_id", row.get("turnId"))
                if type(turn) is str and turn and source_blocked(brain, turn_ids=(turn,)):
                    refused()
    require_current()
    return require_current


def eligible_chat_replay_jobs(brain, candidates, *, ledger=None, cancelled=None):
    """Refuse rows that contain known excluded spans, preserving queue custody."""
    from .unlearning_fence import require_brain_source_fence
    if not candidates:
        return candidates
    fence = require_brain_source_fence(brain)
    allows = literal_span_matcher(brain, fence, cancelled=cancelled)
    if allows is None:
        return candidates
    marker = (fence["revision"], fence["selectionSha256"])
    owner = brain.conversation if ledger is None else ledger
    result = []
    for candidate in candidates:
        if cancelled is not None and cancelled():
            raise InterruptedError("chat replay stopped during its forgetting scan")
        row = owner.payload_by_id("message", str(candidate["humanMessageId"]), learning=True)
        content = row.get("content") if isinstance(row, Mapping) else None
        # Missing/malformed evidence still reaches the existing exact
        # integrity check, which must report the lost receipt.
        if type(content) is not str or allows(content):
            result.append(candidate)
    current = require_brain_source_fence(brain)
    if current is None or (current["revision"], current["selectionSha256"]) != marker:
        raise RuntimeError("native replay policy changed during its forgetting scan")
    return result


def require_eligible_evolution_texts(brain, texts, *, cancelled=None):
    """An isolated candidate must respect its original owner's excluded text."""
    from .unlearning_fence import reject_source, require_brain_source_fence

    if not texts:
        return
    if cancelled is not None and cancelled():
        raise InterruptedError("Evolution stopped before reviewing its text sources")
    fence = require_brain_source_fence(brain)
    if fence is None:
        return
    allows = literal_span_matcher(brain, fence, cancelled=cancelled, require_complete=True)
    reserve = getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)
    with reserve(4096 + 256 * len(texts), "Evolution source verification hashes") if callable(reserve) else nullcontext():
        digests = []
        for text in texts:
            if cancelled is not None and cancelled():
                raise InterruptedError("Evolution stopped during its forgetting scan")
            if type(text) is not str:
                raise ValueError("Evolution source verification requires literal text")
            if allows is not None and not allows(text):
                raise RuntimeError("Evolution cannot learn text containing a passage excluded by forgetting")
            with reserve(4096 + 4 * len(text), "Evolution source UTF-8 verification") if callable(reserve) else nullcontext():
                digests.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
        reject_source(brain, hashes=tuple(digests))
        if require_brain_source_fence(brain) != fence:
            raise RuntimeError("Evolution source exclusions changed during verification")


def eligible_replay_filter(after_sequence, excluded_floor):
    """SQL for `replay AS candidate`; a copied old vector is still old data."""
    after_sequence = max(after_sequence, excluded_floor)
    if excluded_floor == 0:
        return "candidate.sequence>?", (after_sequence,)
    # The replay_sha index also bounds the lookup without loading old BLOBs or
    # retaining a set of all excluded hashes in memory.
    return ("candidate.sequence>? AND NOT EXISTS (SELECT 1 FROM replay AS excluded "
            "WHERE excluded.sha256=candidate.sha256 AND excluded.sequence<=?)"), (after_sequence, excluded_floor)


def _verify_replay_cutoff_rows(connection, cutoff, *, cancelled=None):
    digest, count, maximum = hashlib.sha256(), 0, 0
    if cancelled is not None and cancelled():
        raise InterruptedError("inherited replay stopped before validating its source cutoff")
    for sequence, checksum in connection.execute("SELECT sequence,sha256 FROM replay WHERE sequence<=? ORDER BY sequence", (cutoff["maxSequence"],)):
        if cancelled is not None and cancelled():
            raise InterruptedError("inherited replay stopped while validating its source cutoff")
        digest.update(str(sequence).encode("ascii") + b"\0" + checksum.encode("ascii") + b"\n")
        count += 1; maximum = sequence
    if count != cutoff["count"] or maximum != cutoff["maxSequence"] or digest.hexdigest() != cutoff["checkpointSha256"]:
        raise RuntimeError("native replay prefix differs from its installation-private source cutoff")


def validate_replay_cutoff(owner, cutoff):
    """Validate the immutable physical prefix using IDs/digests, not values."""
    from .unlearning_fence import canonical_sha256
    with owner._connect() as connection:
        _verify_replay_cutoff_rows(connection, cutoff)
    return canonical_sha256(cutoff)


def learning_replay(brain):
    from .offload import DurableReplayBuffer
    from .unlearning_fence import require_brain_source_fence
    owner = brain.replay
    fence = require_brain_source_fence(brain)
    if fence is None: return owner
    if type(owner) is not DurableReplayBuffer:
        raise RuntimeError("excluded replay requires its actual durable owner, not an untracked view")
    cutoff = fence["cutoffs"].get("nativeReplay")
    if cutoff is None:
        if len(owner): raise RuntimeError("old opaque replay needs an exact source cutoff before automatic learning")
        cutoff = {"maxSequence": 0, "count": 0, "checkpointSha256": hashlib.sha256().hexdigest()}
    validate_replay_cutoff(owner, cutoff)
    marker = (fence["revision"], fence["selectionSha256"])
    def validate():
        current = require_brain_source_fence(brain)
        if current is None or (current["revision"], current["selectionSha256"]) != marker:
            raise RuntimeError("native replay policy changed before its learning read")
    return ReplayLearningView(owner, cutoff["maxSequence"], validate=validate)


def parent_replay_floor(brain, source_id, *, source_engine=None, replay_connection=None, cancelled=None):
    from .unlearning_fence import require_brain_source_fence, read_source_fence, marker_for
    fence = require_brain_source_fence(brain)
    cutoffs = []
    if fence is not None:
        row = next((row for row in fence["cutoffs"].get("nativeReplaySources", ()) if row["sourceId"] == source_id), None)
        if row is None:
            raise RuntimeError("retained parent replay has unresolved source provenance; its old rows were preserved, not imported or deleted")
        cutoffs.append(row)
    if source_engine is not None:
        from .persistence import read_json
        metadata = read_json(source_engine / "brain.json")
        source = read_source_fence(str(metadata["brain_id"]), marker=metadata.get("unlearningSourceFence"))
        if source is not None:
            if (source["state"] != "complete" or not source["hostClean"] or not source["nativeClean"]
                    or metadata.get("unlearningSourceFence") != marker_for(source)):
                raise RuntimeError("retained replay source predates its own committed unlearning fence")
            row = source["cutoffs"].get("nativeReplay")
            if row is None: raise RuntimeError("retained source replay has no traceable unlearning cutoff")
            cutoffs.append(row)
    if not cutoffs:
        return 0
    if type(replay_connection) is not sqlite3.Connection or not replay_connection.in_transaction:
        raise RuntimeError("inherited replay exclusions require their held replay reader")
    verified = set()
    for cutoff in cutoffs:
        identity = (cutoff["maxSequence"], cutoff["count"], cutoff["checkpointSha256"])
        if identity not in verified:
            _verify_replay_cutoff_rows(replay_connection, cutoff, cancelled=cancelled)
            verified.add(identity)
    return max(row["maxSequence"] for row in cutoffs)


class ReplayLearningView(Sequence):
    def __init__(self, owner, floor, *, validate=lambda: None):
        from .offload import DurableReplayBuffer

        if type(owner) is not DurableReplayBuffer or type(floor) is not int or not 0 <= floor <= (1 << 53) - 1:
            raise ValueError("eligible replay requires its actual durable owner and exact policy floor")
        if not callable(validate): raise TypeError("eligible replay guard must remain callable")
        self.owner, self.floor, self.validate = owner, floor, validate

    def __len__(self):
        self.validate()
        condition, args = eligible_replay_filter(0, self.floor)
        with closing(self.owner._connect()) as connection:
            return int(connection.execute(f"SELECT COUNT(*) FROM replay AS candidate WHERE {condition}", args).fetchone()[0])

    def _read(self, *, position=None, after=None):
        self.validate()
        offset = " OFFSET ?" if position is not None else ""
        condition, arguments = eligible_replay_filter(after or 0, self.floor)
        if position is not None: arguments += (position,)
        with closing(self.owner._connect()) as connection, connection:
            # Pin eligibility, row size and payload to a single read snapshot.
            connection.execute("BEGIN")
            item = connection.execute(f"SELECT sequence,shape_json,length(payload) FROM replay AS candidate WHERE {condition} ORDER BY sequence LIMIT 1" + offset,
                                      arguments).fetchone()
            if item is None: return None
            geometry = self.owner.__dict__.get("_ultra_history_geometry")
            if geometry is not None:
                from .ultra_history_geometry import UltraHistoryGeometry
                if type(geometry) is not UltraHistoryGeometry:
                    raise ValueError("eligible replay cannot substitute a native geometry owner")
                self.validate()
                return int(item[0]), self.owner._read_native_geometry_row(connection, item, geometry)
            reserve = getattr(self.owner.policy, "reserve_ram", None)
            with reserve(65536 + int(item[2]) * 4, "One eligible native replay row") if callable(reserve) else nullcontext():
                self.validate()
                row = connection.execute("SELECT sequence,sha256,dtype,shape_json,payload FROM replay WHERE sequence=? AND shape_json=? AND length(payload)=?", item).fetchone()
                if row is None: raise RuntimeError("eligible native replay changed after its row admission")
                return int(item[0]), self.owner._decode(row)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        if type(index) is not int: raise TypeError("eligible replay indexes must be exact integers")
        length = len(self)
        position = index + length if index < 0 else index
        if not 0 <= position < length: raise IndexError("eligible replay index out of range")
        item = self._read(position=position)
        if item is None: raise IndexError("eligible replay changed before its indexed read")
        return item[1]

    def __iter__(self):
        after = self.floor
        while True:
            item = self._read(after=after)
            if item is None: return
            after, value = item
            yield value


__all__ = ["ReplayLearningView", "learning_replay", "validate_replay_cutoff", "parent_replay_floor", "eligible_replay_filter"]
