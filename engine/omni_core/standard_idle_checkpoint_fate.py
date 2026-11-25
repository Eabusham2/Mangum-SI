"""Exact ordinary-tier idle JSON replacement fate, not an Ultra owner.

An atomic writer may replace brain.json and then lose its acknowledgement.
Only an actual live idle publication/completion plus its unique full candidate
SHA can witness that outcome. Unknown selections retain the same source and
convenience pointers until a finite read-only resolution; they are not guessed
uncommitted and never authorize repeating idle cognition or delivery.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import threading


SLOT = "_standard_idle_checkpoint_fate"
_KEY = object()
_CHUNK = 65536


class StandardIdleCommitUncertain(RuntimeError):
    def __init__(self, owner, cause=None):
        self.retirement_owner, self.operation_error = owner, cause
        self.committed, self.uncertain, self.recoverable = None, True, True
        self.brain_id, self.job_id, self.trace_id = owner.brain.brain_id, owner.job_id, owner.trace_id
        super().__init__("idle metadata selection is uncertain; retain its exact source and resolve before continuing")


class StandardIdleFateCleanupError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.operation_error = owner, cause
        self.committed, self.uncertain = owner.state == "committed", owner.state == "uncertain"
        super().__init__("idle metadata fate retains its exact acknowledgement/cleanup custody")


def _bound(value):
    if type(value) is str: return 128 + len(value) * 8
    if type(value) is dict: return 256 + sum(128 + _bound(key) + _bound(item) for key, item in value.items())
    if type(value) in (tuple, list): return 128 + sum(64 + _bound(item) for item in value)
    return 64


def _digest(value):
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest, count = hashlib.sha256(), 0
    for text in encoder.iterencode(value):
        for start in range(0, len(text), 16384):
            raw = text[start:start + 16384].encode("utf-8")
            digest.update(raw); count += len(raw)
    return count, digest.hexdigest()


def _identity(info): return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class StandardIdleCheckpointFate:
    def __init__(self, key, brain, metadata):
        if key is not _KEY or brain.config.hardware_tier == "ultra-workstation":
            raise ValueError("ordinary idle fate needs its actual standard checkpoint source")
        from .idle_speech import StandardIdleSpeechPublication, IdleSpeechCompletion, STANDARD_SLOT, COMPLETION_SLOT
        from .idle_steering import IdleCognitionCompletion, COGNITION_SLOT
        publication, completion = brain.__dict__.get(STANDARD_SLOT), brain.__dict__.get(COMPLETION_SLOT)
        cognition = brain.__dict__.get(COGNITION_SLOT)
        if sum(value is not None for value in (publication, completion, cognition)) != 1:
            raise ValueError("ordinary idle fate needs exactly one real publication or completion")
        owner = publication if publication is not None else completion if completion is not None else cognition
        expected_type = StandardIdleSpeechPublication if publication is not None else IdleSpeechCompletion if completion is not None else IdleCognitionCompletion
        if (type(owner) is not expected_type or owner.brain is not brain or not owner.active
                or type(metadata) is not dict or metadata.get("brain_id") != brain.brain_id):
            raise ValueError("ordinary idle candidate has a foreign live source owner")
        self.key, self.brain, self.owner, self.metadata = key, brain, owner, metadata
        self.publication, self.cognition = publication is not None, cognition is not None
        self.job_id, self.trace_id = (None, owner.trace_id) if self.cognition else (owner.job_id, None)
        self.owner_type = type(owner)
        self.source_slot = COGNITION_SLOT if self.cognition else STANDARD_SLOT if self.publication else COMPLETION_SLOT
        self.state, self.busy, self.closed = "preparing", False, False
        self.lease, self.directory, self.directory_identity = None, None, None
        self.expected, self.before, self.rollback = None, None, None
        self._lock, self.thread = threading.RLock(), threading.get_ident()
        self.engine = Path(brain.engine_path).resolve(strict=True)
        self.owner_digest = _digest(owner.record if self.publication else owner.receipt)

    def _require_custody(self):
        if (self.key is not _KEY or self.closed or self.brain.__dict__.get(SLOT) is not self
                or self.brain.config.hardware_tier == "ultra-workstation"):
            raise ValueError("ordinary idle fate capability is expired or belongs to another brain/job")

    def _require(self):
        self._require_custody()
        if (self.owner.brain is not self.brain or type(self.owner) is not self.owner_type
                or (self.owner.trace_id != self.trace_id if self.cognition else self.owner.job_id != self.job_id)):
            raise ValueError("ordinary idle fate source belongs to another brain/job")
        source = self.owner.record if self.publication else self.owner.receipt
        if _digest(source) != self.owner_digest: raise ValueError("ordinary idle source receipt changed during fate resolution")

    def _live(self):
        self._require()
        if not self.owner.active or self.brain.__dict__.get(self.source_slot) is not self.owner:
            raise ValueError("idle atomic publication requires its exact active live source slot")
        if self.publication:
            with self.owner.read_scope(): self.owner.validate()
        else: self.owner.validate()

    def _source_matches_metadata(self):
        from .idle_speech import validate_idle_speech_record, validate_completed_idle_speech
        if self.publication:
            record = self.metadata.get("idle_speech")
            validate_idle_speech_record(record, brain_id=self.brain.brain_id)
            if record != self.owner.record or record["kind"] != "standard" or record["checkpointId"] != self.owner.identifier:
                raise ValueError("ordinary idle candidate differs from its exact publication checkpoint")
        elif self.cognition:
            from .idle_steering import validate_completed_idle_handoffs
            receipts = validate_completed_idle_handoffs(self.metadata.get("completed_idle_handoffs", []), brain_id=self.brain.brain_id)
            if (self.metadata.get("idle_speech") is not None or self.metadata.get("ultra_idle_speech") is not None
                    or self.owner.receipt not in receipts):
                raise ValueError("ordinary idle cognition completion is absent from its unique candidate")
        else:
            receipts = validate_completed_idle_speech(self.metadata.get("completed_idle_speech", []), brain_id=self.brain.brain_id)
            if self.metadata.get("idle_speech") is not None or self.owner.receipt not in receipts:
                raise ValueError("ordinary idle completion is absent from its unique candidate")
        if (self.metadata.get("mutable_state") != self.brain.mutable_state_manifest
                or (self.metadata.get("substrate") or {}).get("persistence") != self.brain.memory.persistence_manifest):
            raise ValueError("ordinary idle candidate lost its actual staged neural/substrate pointers")

    def _open_directory(self):
        if Path(self.brain.engine_path).resolve(strict=True) != self.engine:
            raise ValueError("ordinary idle engine path changed from its actual candidate directory")
        if self.directory is None:
            descriptor = os.open(self.engine, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            info = os.fstat(descriptor)
            if not stat.S_ISDIR(info.st_mode): os.close(descriptor); raise ValueError("idle parent directory is not owned")
            identity = info.st_dev, info.st_ino
            if self.directory_identity is not None and identity != self.directory_identity:
                os.close(descriptor); raise ValueError("idle parent directory identity changed")
            self.directory, self.directory_identity = descriptor, identity
        info = os.fstat(self.directory)
        path = self.engine.stat()
        if (info.st_dev, info.st_ino) != self.directory_identity or (path.st_dev, path.st_ino) != self.directory_identity:
            raise ValueError("idle selected directory is no longer its exact source")

    def selected(self):
        self._open_directory()
        try: descriptor = os.open("brain.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=self.directory)
        except FileNotFoundError: return None
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1: raise ValueError("idle selected metadata is not an isolated regular file")
            digest, remaining = hashlib.sha256(), before.st_size
            while remaining:
                part = os.read(descriptor, min(_CHUNK, remaining))
                if not part: raise ValueError("idle selected metadata ended during bounded verification")
                digest.update(part); remaining -= len(part)
            after = os.fstat(descriptor)
            named = os.stat("brain.json", dir_fd=self.directory, follow_symlinks=False)
            if os.read(descriptor, 1) or _identity(before) != _identity(after) or _identity(before) != _identity(named):
                raise ValueError("idle selected metadata changed during bounded verification")
            return _identity(before), digest.hexdigest()
        finally: os.close(descriptor)

    def prepare(self):
        self._live(); self._source_matches_metadata()
        self.lease = self.brain.resource_policy.reserve_ram(_bound(self.metadata) * 3 + 2 * _CHUNK,
            "ordinary idle exact candidate and bounded selected-file fate proof")
        self._live(); self._source_matches_metadata()
        self.expected = _digest(self.metadata)
        self.before = self.selected()
        self.brain.resource_policy.require_disk(self.expected[0] * 2 + _CHUNK, "ordinary idle atomic parent metadata")
        self._live(); self._source_matches_metadata()
        if _digest(self.metadata) != self.expected: raise ValueError("ordinary idle candidate changed during admission")

    def selection(self):
        self._require()
        if _digest(self.metadata) != self.expected: raise ValueError("ordinary idle candidate changed during write acknowledgement")
        selected = self.selected()
        if selected is not None and (selected[0][2], selected[1]) == self.expected: return "committed"
        if self.before is not None and selected == self.before: return "uncommitted"
        return "uncertain"

    def acknowledge(self, callback=None):
        self._require(); self._source_matches_metadata()
        self.state = "committed"
        self.owner._global_committed = True
        self.brain.__dict__["_idle_speech_manifest"] = self.metadata.get("idle_speech")
        if callback is not None: callback()

    def close(self):
        if self.closed: return
        # Retiring an exact held FD/lease does not accept a source as saved.
        # A failed admission may itself expose source drift; do not let that
        # prevent this issuer from releasing its already-owned scratch.
        self._require_custody()
        if self.state == "uncertain": raise StandardIdleCommitUncertain(self)
        try:
            if self.directory is not None:
                try: info = os.fstat(self.directory)
                except OSError as error:
                    if error.errno != errno.EBADF: raise
                    self.directory = None
                else:
                    if (info.st_dev, info.st_ino) != self.directory_identity:
                        raise ValueError("idle fate refuses closing a reused foreign descriptor")
                    os.close(self.directory); self.directory = None
            if self.lease is not None: self.lease.release(); self.lease = None
        except BaseException as cause: raise StandardIdleFateCleanupError(self, cause) from cause
        if self.brain.__dict__.get(SLOT) is self: self.brain.__dict__.pop(SLOT)
        self.closed = True
        self.metadata = self.owner = self.brain = self.rollback = None


def standard_idle_fate_requires_retention(brain, owner=None):
    value = brain.__dict__.get(SLOT)
    if value is None: return False
    if type(value) is not StandardIdleCheckpointFate or value.brain is not brain:
        raise ValueError("ordinary idle fate retention has another source owner")
    return not value.closed and value.state == "uncertain"


def attach_standard_idle_rollback(brain, rollback):
    value = brain.__dict__.get(SLOT)
    if type(value) is not StandardIdleCheckpointFate or value.brain is not brain or value.state != "uncertain" or not callable(rollback):
        raise ValueError("idle rollback custody requires its actual unresolved checkpoint")
    value.rollback = rollback


def resolve_standard_idle_fate(brain):
    value = brain.__dict__.get(SLOT)
    if value is None: return None
    if type(value) is not StandardIdleCheckpointFate or value.brain is not brain: raise ValueError("foreign idle fate witness")
    if not value._lock.acquire(blocking=False): raise RuntimeError("another idle metadata publisher is still active")
    try:
        if value.busy or value.state == "preparing": raise RuntimeError("idle metadata publication cannot reenter its own fate proof")
        value.busy = True
        if value.state == "uncertain":
            try: outcome = value.selection()
            except BaseException as cause: raise StandardIdleCommitUncertain(value, cause) from cause
            if outcome == "committed": value.acknowledge()
            elif outcome == "uncommitted" and value.rollback is not None:
                value._source_matches_metadata(); value.rollback(); value.state = "uncommitted"
            else: raise StandardIdleCommitUncertain(value)
        outcome = value.state
        value.close()
        return {"committed": outcome == "committed", "resolved": True}
    finally:
        value.busy = False
        value._lock.release()


def write_standard_idle_metadata(brain, metadata, *, write, commit_callback=None):
    resolve_standard_idle_fate(brain)
    value = StandardIdleCheckpointFate(_KEY, brain, metadata)
    brain.__dict__[SLOT] = value
    with value._lock:
        value.busy = True
        attempted, operation = False, None
        try:
            value.prepare(); attempted = True
            try: write(Path(brain.engine_path) / "brain.json", metadata)
            except BaseException as error: operation = error
            try: value.state = value.selection()
            except BaseException as cause:
                value.state = "uncertain"
                raise StandardIdleCommitUncertain(value, operation or cause) from cause
            if value.state == "committed": value.acknowledge(commit_callback)
            elif value.state == "uncertain": raise StandardIdleCommitUncertain(value, operation)
            if operation is not None:
                operation.committed = value.state == "committed"
                raise operation
            if value.state != "committed": raise RuntimeError("idle atomic writer returned without selecting its actual unique candidate")
        finally:
            value.busy = False
            if not attempted: value.state = "uncommitted"
            if value.state != "uncertain": value.close()


__all__ = ["write_standard_idle_metadata", "resolve_standard_idle_fate", "standard_idle_fate_requires_retention",
    "attach_standard_idle_rollback", "StandardIdleCommitUncertain", "StandardIdleFateCleanupError", "SLOT"]
