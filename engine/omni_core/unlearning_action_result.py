"""Keep exact forgotten text out of automatic completed-action learning."""
from collections.abc import Mapping
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from uuid import UUID

from . import unlearning_fence
from .unlearning_replay import LiteralSpanScanLimit, literal_span_matcher


_MAX_EVIDENCE_BYTES = 1024 * 1024


class AutomaticActionResultRefused(RuntimeError):
    """A pre-mutation refusal; the original effect and evidence remain intact."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__("Automatic tool-result learning contains an excluded text span" if reason == "excluded-span"
                         else "Automatic tool-result learning could not verify the full forgetting scan")

    def rpc_data(self, evidence_id):
        return {"automaticActionResultRefused": True, "reason": self.reason, "evidenceId": evidence_id}


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("automatic tool-result learning stopped during its forgetting scan")


def _unique_json_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AutomaticActionResultRefused("scan-unverified")
        result[key] = value
    return result


def _guard(brain, cancelled):
    fence = unlearning_fence.require_brain_source_fence(brain)
    if fence is None:
        return None
    if not fence["selected"]:
        # Retained ledger exclusions still matter even without a current
        # span entry. With neither source there is nothing to scan.
        ledger = getattr(brain, "conversation", None)
        if ledger is None or ledger.connection.execute("SELECT 1 FROM unlearning_learning_exclusions "
                "WHERE source_text_sha256 IS NOT NULL LIMIT 1").fetchone() is None:
            return None
    allows = literal_span_matcher(brain, fence, cancelled=cancelled, require_complete=True)

    def scan(serialized=None, *, record=None):
        try:
            _check_cancelled(cancelled)
            # A retained wire record can teach both serialized and decoded
            # text; an already typed route receipt has no additional wire.
            digests = set()

            def inspect_text(value):
                if allows is not None and not allows(value):
                    raise AutomaticActionResultRefused("excluded-span")
                digests.add(sha256(value.encode("utf-8")).hexdigest())

            if serialized is not None:
                inspect_text(serialized)
                record = json.loads(serialized, object_pairs_hook=_unique_json_fields)
            if type(record) is not dict:
                raise AutomaticActionResultRefused("scan-unverified")
            pending = [record]
            while pending:
                _check_cancelled(cancelled)
                value = pending.pop()
                if type(value) is str:
                    inspect_text(value)
                    # Record ingestion strips boundaries and NULs; role
                    # content can teach the cleaned text, not its JSON wire.
                    cleaned = value.replace("\0", "").strip()
                    if cleaned and cleaned != value:
                        inspect_text(cleaned)
                elif type(value) is dict:
                    pending.extend(value.keys())
                    pending.extend(value.values())
                elif type(value) in (list, tuple):
                    pending.extend(value)
            if unlearning_fence.source_blocked(brain, hashes=digests):
                raise AutomaticActionResultRefused("excluded-span")
        except (LiteralSpanScanLimit, ValueError, RecursionError):
            raise AutomaticActionResultRefused("scan-unverified") from None
        if unlearning_fence.require_brain_source_fence(brain) != fence:
            raise RuntimeError("automatic tool-result forgetting policy changed during its scan")

    return scan


def admit_tool_route_source(brain, *, event_id, turn_id, utterance, tool_id, action, arguments, cancelled=None):
    """Route credit is a separate retryable learner; recheck its actual operands."""
    fence = unlearning_fence.require_brain_source_fence(brain)

    def require_current():
        if unlearning_fence.require_brain_source_fence(brain) != fence:
            raise RuntimeError("Tool-route source exclusions changed before the update was committed")

    if fence is None:
        return require_current
    if unlearning_fence.source_blocked(brain, logical_ids=("action:" + event_id,) if event_id else (),
            turn_ids=(turn_id,) if turn_id else ()):
        raise AutomaticActionResultRefused("excluded-span")
    scan = _guard(brain, cancelled)
    if scan is not None:
        from .standard_action_selection import metadata_bound

        record = {"utterance": utterance, "toolId": tool_id, "action": action, "arguments": arguments}
        try:
            extent = metadata_bound(record)
        except (ValueError, RecursionError):
            raise AutomaticActionResultRefused("scan-unverified") from None
        if extent > 8 * _MAX_EVIDENCE_BYTES:
            raise AutomaticActionResultRefused("scan-unverified")
        reserve = getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)
        with reserve(65536 + 3 * extent, "Completed tool-route forgetting source") if callable(reserve) else nullcontext():
            scan(record=record)
    require_current()
    return require_current


def reject_completed_action_payload(brain, payload_json, *, cancelled=None):
    """Inspect the exact admitted native payload without rewriting it."""
    scan = _guard(brain, cancelled)
    if scan is not None:
        scan(payload_json)


def admit_completed_action_evidence(brain, evidence_id, execution_id, evidence_path, evidence_sha256, provenance, *, cancelled=None):
    """Validate the ordinary source identity and scan only its exact owned spool."""
    source_provenance = provenance if isinstance(provenance, Mapping) else {}
    unlearning_fence.reject_source(brain,
        logical_ids=("evidence:" + evidence_id, "action:" + str(source_provenance.get("actionEventId", ""))),
        hashes=(evidence_sha256,), turn_ids=(str(source_provenance.get("chatTurnId", "")),))
    if not brain._sha256_identifier(evidence_id) or not brain._sha256_identifier(evidence_sha256):
        raise ValueError("completed action evidence identity is invalid")
    try:
        UUID(execution_id)
    except (ValueError, AttributeError, TypeError) as error:
        raise ValueError("completed action execution identity is invalid") from error
    if (not isinstance(provenance, Mapping)
            or provenance.get("format") != "omni-completed-action-result-v1"
            or not all(isinstance(provenance.get(key), str) and provenance[key]
                for key in ("actionEventId", "toolId", "action", "completedAt"))):
        raise ValueError("completed action provenance is invalid")
    base = Path(brain.engine_path).absolute()
    directory = base / "action-result-learning" / "evidence"
    expected = directory / (evidence_id + ".jsonl")
    if Path(evidence_path).absolute() != expected:
        raise ValueError("completed action evidence must be its exact owned spool")
    for component in (base, base / "action-result-learning", directory):
        if component.is_symlink() or not component.is_dir():
            raise ValueError("completed action evidence directory is unsafe")
    if expected.is_symlink() or not expected.is_file() or expected.stat().st_size < 1:
        raise ValueError("completed action evidence is unavailable")
    reject_completed_action_evidence(brain, expected, evidence_sha256, cancelled=cancelled)
    return expected


def reject_completed_action_evidence(brain, path, expected_sha256, *, cancelled=None):
    """Inspect the sealed ordinary spool before native credit or ingestion."""
    scan = _guard(brain, cancelled)
    if scan is None:
        return
    _check_cancelled(cancelled)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size < 1:
        raise ValueError("completed action forgetting scan requires the exact owned evidence file")
    if before.st_size > _MAX_EVIDENCE_BYTES:
        raise AutomaticActionResultRefused("scan-unverified")

    def identity(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    stamp = identity(before)
    reserve = getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with (reserve(65536 + 32 * before.st_size, "Completed action forgetting source JSON") if callable(reserve) else nullcontext(),
          os.fdopen(os.open(path, flags), "rb") as source):
        if identity(os.fstat(source.fileno())) != stamp:
            raise ValueError("completed action evidence changed before its forgetting scan")
        raw = source.read(before.st_size + 1)
        if len(raw) != before.st_size or sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("completed action evidence no longer matches its forgetting scan seal")
        try:
            scan(raw.decode("utf-8", errors="strict"))
        except UnicodeError:
            raise AutomaticActionResultRefused("scan-unverified") from None
        if identity(os.fstat(source.fileno())) != stamp or identity(path.lstat()) != stamp:
            raise ValueError("completed action evidence changed during its forgetting scan")
