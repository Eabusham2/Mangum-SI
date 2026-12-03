"""Atomic same-turn execution checkpoints, separate from learned checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import time
import threading
import uuid
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path

import torch

from .execution_state_codec import ExecutionStateReader, ExecutionStateWriter, file_digest
from .persistence import atomic_write_json, read_json


_FINALIZATION_RESTORE_KEY = object()
_FINALIZATION_RESTORES = weakref.WeakSet()
_FINALIZATION_SOURCE_KEY = object()
_FINALIZATION_SOURCES = weakref.WeakSet()
_STANDARD_RESTORE_KEY = object()
_STANDARD_RESTORES = weakref.WeakSet()
_ORDINARY_PUBLICATIONS = weakref.WeakSet()
_ORDINARY_COMPLETION_PENDING = weakref.WeakSet()
_ORDINARY_SLOT = "_ordinary_pending_execution_publication"
_MINI_VISIBLE_STAGE = ContextVar("omni_mini_visible_checkpoint_stage", default=None)
UNSELECTED_FORMAT = "omni-native-unselected-execution-evidence"
UNSELECTED_FILE = "UNSELECTED.json"


def _unselected_files(directory):
    """Only this existing capsule's file grammar, never an orphan sweep."""
    for parent, prefix in ((directory, ""), (directory / "diagnostic", "diagnostic/")):
        if prefix and not parent.exists(): continue
        info = parent.lstat()
        if parent.is_symlink() or not stat.S_ISDIR(info.st_mode): raise ValueError("unselected evidence directory is linked/special")
        with os.scandir(parent) as entries:
            for entry in entries:
                if not prefix and entry.name == UNSELECTED_FILE: continue
                if not prefix and entry.name == "diagnostic" and entry.is_dir(follow_symlinks=False): continue
                allowed = (entry.name in ("manifest.json", "controls.safetensors", "changed.sqlite") if prefix else
                    re.fullmatch(r"(?:t-[0-9]+\.safetensors|recall-[0-9]+\.sqlite3|m-[a-f0-9]{64}\.json)", entry.name) is not None)
                current = entry.stat(follow_symlinks=False)
                if not allowed or not stat.S_ISREG(current.st_mode) or entry.is_symlink() or current.st_nlink != 1:
                    raise ValueError("unselected evidence contains an undeclared/link/special file")
                yield prefix + entry.name, current


def _unselected_layout(directory):
    count, names, signature = 0, 0, 0
    for name, info in _unselected_files(directory):
        count += 1; names += len(name)
        signature ^= int.from_bytes(hashlib.sha256(repr((name, info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)).encode("utf8")).digest(), "little")
    return count, names, signature


def _unselected_census(directory):
    from .ultra_whole_brain_catalog import _owned_fd
    result = {}
    for name, before in _unselected_files(directory):
        with _owned_fd(directory, name, before.st_size) as fd:
            sha = hashlib.sha256()
            while True:
                part = os.read(fd, 32768)  # Old+new immutable chunks coexist within the prepaid 64KiB window.
                if not part: break
                sha.update(part)
            current = os.fstat(fd)
            if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_ctime_ns) != (current.st_dev, current.st_ino, current.st_mtime_ns, current.st_ctime_ns):
                raise ValueError("unselected evidence changed during bounded census")
        result[name] = {"sha256": sha.hexdigest(), "bytes": before.st_size}
    return result


def same_execution_source(left, right):
    """Terminal/worker DATA may advance; none of the original source may."""
    if type(left) is not dict or type(right) is not dict: return False
    return ({k: v for k, v in left.items() if k not in ("status", "worker")} ==
        {k: v for k, v in right.items() if k not in ("status", "worker")})


def _mini_visible_generation(value):
    return (type(value) is dict and value.get("version") == 2
        and type(value.get("frontier")) is dict and value["frontier"].get("phase") == "native-text-token-boundary"
        and value.get("phase") in ("single-pass", "selected-replay") and type(value.get("binding")) is dict
        and type(value["binding"].get("miniSource")) is dict and "basicSource" not in value["binding"])


def _sync_ordinary_root(proof):
    # The actual proof retains THIS selected directory across ACK loss.
    if proof.directory is not None: os.fsync(proof.directory)
    elif proof.nt_directory is not None:
        import ctypes
        from ctypes import wintypes
        api, handle = proof.nt_directory
        api.FlushFileBuffers.argtypes = (wintypes.HANDLE,); api.FlushFileBuffers.restype = wintypes.BOOL
        if not api.FlushFileBuffers(handle): raise ctypes.WinError(ctypes.get_last_error())
    else: raise RuntimeError("ordinary capsule has no retained actual Root directory durability handle")


def _ordinary_neural_files(brain, binding):
    from .ultra_whole_brain_catalog import _owned_fd
    generation = brain.state_store._generation(binding["mutable"])
    result = {}
    for role, name in (("core", "core.safetensors"), ("plasticity", "plasticity.safetensors")):
        expected = generation["roles"][role]
        source_name = "state/" + expected["path"] if "basicSource" in binding or "miniSource" in binding else name
        with _owned_fd(brain.engine_path, source_name, expected["bytes"]) as fd:
            sha = hashlib.sha256()
            while True:
                part = os.read(fd, 65536)
                if not part: break
                sha.update(part)
            if sha.hexdigest() != expected["sha256"]: raise ValueError("ordinary capsule compatibility file differs from its SAME actual MSS role")
        result[name] = {"sha256": expected["sha256"], "bytes": expected["bytes"]}
    return result


class OrdinaryFinalizationPublication:
    """One original finisher's capsule in the EXISTING Store and Root writer.

    The Root FILE observer is authority for selection. Local child selection,
    an active.json write, exceptions and saved flags are not Root receipts.
    An unknown writer keeps this actor, original reader/journal and observer.
    """
    def __init__(self, store, brain, context, cursor, *, phase, worker_state, journal, continuation):
        from .chat_finalization import require_finalization_checkpoint_source
        from .chat_output_custody import chat_output_finalization_origin, require_chat_output_request
        from .parameter_diagnostics import ParameterDeltaJournal
        require_finalization_checkpoint_source(cursor, brain, context, phase=phase, worker_state=worker_state, continuation=continuation)
        scope = chat_output_finalization_origin(brain); require_chat_output_request(scope)
        if (scope.brain is not brain or scope.permit.finalization_cursor is not cursor or scope.source_reader is None
                or cursor.origin is not scope or cursor._journal is not journal or type(journal) is not ParameterDeltaJournal
                or store.brain_id != brain.brain_id or store.engine != Path(brain.engine_path)):
            raise ValueError("ordinary capsule needs its SAME actual request/source/journal/Store")
        self.store, self.brain, self.root, self.scope, self.cursor = store, brain, scope.root, scope, cursor
        self.context, self.phase, self.worker, self.journal, self.continuation = context, phase, worker_state, journal, continuation
        from .ultra_execution_sources import fingerprint
        self._worker_sha, self._continuation_sha = fingerprint(worker_state), fingerprint(continuation)
        self.session, self.thread = scope.execution_session, threading.get_ident()
        if self.session is not None:
            from .connected_execution import ConnectedExecutionSession
            if type(self.session) is not ConnectedExecutionSession or self.session.root is not self.root or self.session.brain is not brain:
                raise ValueError("ordinary capsule has another inherited original Root/source")
        self.identifier, self.active, self.saving = uuid.uuid4().hex, True, None
        self.directory = store.root / self.identifier
        self.record = self.payload = self.files = self.receipt = self.error = None
        self.child_observation = self.root_observation = None
        self.child_staged = self.root_selected = self.durable = self.derived = False
        self._source_checksum = None
        self._observers, self._capture_done, self._busy = ExitStack(), False, False
        self._metadata_lease = None
        self._metadata_admission = {"started": False, "error": None}
        self._unselected_lease, self._unselected_error, self._unselected_manifest = None, None, None
        self._unselected_layout = None
        self._unselected_admitting = False
        self._clock = brain._owned_activity_clock(); self._paused_before = self._clock.paused
        _ORDINARY_PUBLICATIONS.add(self)
        for owner in (brain, self.root):
            if owner.__dict__.get(_ORDINARY_SLOT) is not None: raise RuntimeError("another ordinary capsule owns this Root")
        for owner in (brain, self.root): owner.__dict__[_ORDINARY_SLOT] = self

    def require(self):
        from .chat_output_custody import require_chat_output_request
        if (type(self) is not OrdinaryFinalizationPublication or self not in _ORDINARY_PUBLICATIONS or not self.active
                or threading.get_ident() != self.thread or any(owner.__dict__.get(_ORDINARY_SLOT) is not self for owner in (self.brain, self.root))):
            raise ValueError("ordinary capsule lost its actual original owner/thread")
        require_chat_output_request(self.scope)
        self.cursor.require(self.brain, self.context)
        from .ultra_execution_sources import fingerprint
        if fingerprint(self.worker) != self._worker_sha or fingerprint(self.continuation) != self._continuation_sha:
            raise ValueError("ordinary capsule changed original worker/continuation DATA")
        if self.session is not None:
            from .connected_execution_owner import BorrowedRegionalOwner, _BORROWED
            if (type(self.session.owner) is not BorrowedRegionalOwner or self.session.owner not in _BORROWED
                    or self.session.owner.closed or self.session.owner.brain is not self.brain
                    or self.session.closed or self.session.root is not self.root
                    or self.root.__dict__.get("_connected_execution_active") != self.session.entry["id"]):
                raise ValueError("ordinary capsule lost its original registered borrowed participant")
        if self._source_checksum is not None and self.brain.parameter_checksum() != self._source_checksum:
            raise ValueError("ordinary capsule cannot replace its original learned source")
        if self._capture_done:
            if fingerprint(self.record) != self._record_fingerprint:
                raise ValueError("ordinary capsule changed its original sealed descriptor")
            from .ultra_whole_brain_catalog import _owned_fd
            ranges = list(self.files.items()) + [("diagnostic/" + name, descriptor) for name, descriptor in self._journal_files.items()]
            ranges.append(("m-" + self.record_sha + ".json", {"bytes": self._record_bytes, "sha256": self.record_sha}))
            for name, descriptor in ranges:
                with _owned_fd(self.directory, name, descriptor["bytes"]) as fd:
                    sha = hashlib.sha256()
                    while True:
                        part = os.read(fd, 65536)
                        if not part: break
                        sha.update(part)
                    if sha.hexdigest() != descriptor["sha256"]: raise ValueError("ordinary capsule activity bytes changed")
            manifest = self.directory / "diagnostic" / "manifest.json"
            if manifest.is_symlink(): raise ValueError("ordinary diagnostic manifest is linked")
            with _owned_fd(self.directory, "diagnostic/manifest.json", manifest.stat().st_size) as fd:
                sha = hashlib.sha256()
                while True:
                    part = os.read(fd, 65536)
                    if not part: break
                    sha.update(part)
                if sha.hexdigest() != self.record["journal"]["manifestSha256"]:
                    raise ValueError("ordinary capsule changed its original exported diagnostic manifest")
        return self

    def prepare(self):
        self.require()
        from .chat_finalization_checkpoint import prepare_ordinary_finalization_checkpoint
        self.receipt = prepare_ordinary_finalization_checkpoint(self)
        self._clock.pause()
        self.store._root(create=True); self.directory.mkdir(mode=0o700)
        info = self.directory.lstat(); self._directory_identity = info.st_dev, info.st_ino
        from .root_metadata_publication import observe_root_metadata_publication
        self.root_observation = self._observers.enter_context(observe_root_metadata_publication(self.root, self.acknowledge_root))
        if self._busy: raise RuntimeError("ordinary capsule cannot stack its original Save")
        self.saving, self._busy = self.brain, True
        try:
            with self.scope.source_reader.admission_guard(self.cursor):
                if self.session is None:
                    from .basic_learning import basic_domain_for_brain
                    if basic_domain_for_brain(self.brain) is not None:
                        from .basic_sensory_learning import commit_basic_observed_phase
                        if commit_basic_observed_phase(self.brain) is None: self.brain.save()
                    else: self.brain.save()
                else:
                    # This existing borrowed view intentionally shadows Save:
                    # serializing its shared Root pager under a parent ID is
                    # forbidden. Keep its exact original neural pointers and
                    # publish only paused-clock/capsule DATA in its private
                    # runtime, then require the ACTUAL Root queue callback.
                    self.bound_record(self.brain)
                    from .connected_execution import persist_borrowed_generation_clock
                    persist_borrowed_generation_clock(self.brain, self.context["turn_id"], self.session.entry["sourceBindingId"],
                        _finalization_publication=self)
                    self.child_staged = True
        finally: self.saving, self._busy = None, False
        if self.record is None: raise RuntimeError("actual ordinary Save did not stage its capsule")
        if self.root is not self.brain:
            if not self.child_staged: raise RuntimeError("inherited capsule has no exact staged original source")
            # This pointer remains CHILD DATA, never the global handoff.
            self.store._publish(self.directory, self.record); self.derived = True
            return self.record
        return self.finish()

    def bound_record(self, brain):
        self.require()
        if brain is not self.brain or self.saving is not brain or self.record is not None:
            raise RuntimeError("capsule staging is outside its actual original Save")
        from .execution_rng import capture_execution_rng
        from .execution_compatibility import capture_execution_compatibility
        from .basic_learning import basic_domain_for_brain
        basic = basic_domain_for_brain(brain) is not None
        compatibility = capture_execution_compatibility(brain.device)
        if basic:
            from .basic_execution_state import basic_private_rng_marker
            rng = {"privateRngOwner": basic_private_rng_marker(brain)}
        else: rng = {"globalRng": capture_execution_rng(brain.device)}
        binding_state = binding_state_for(brain, self.context["turn_id"])
        saved_source = brain.state_store._generation(binding_state["mutable"])
        checksum = saved_source.get("metadata", {}).get("parameterChecksum")
        if checksum != binding_state["coreSha256"]:
            raise ValueError("ordinary capsule is not the actual staged learned MSS boundary")
        # Actual Save first drains its existing admitted pending updates. The
        # immutable staged MSS, not a new post-callback raw baseline, chooses
        # the source checksum here. No token/context/journal is replaced.
        self._source_checksum = checksum
        binding = hashlib.sha256(canonical(binding_state)).hexdigest()
        diagnostic = self.journal.export_resume_state(self.directory / "diagnostic", binding_id=binding)
        diagnostic_data = self.store._read(self.directory / "diagnostic" / "manifest.json")
        if diagnostic_data.get("bindingId") != binding or type(diagnostic_data.get("files")) is not dict:
            raise ValueError("ordinary capsule diagnostic export has another original binding")
        self._journal_files = diagnostic_data["files"]
        if set(self._journal_files) != {"changed.sqlite", "controls.safetensors"}:
            raise ValueError("ordinary capsule has another existing diagnostic file closure")
        writer = ExecutionStateWriter(self.directory, policy=self.store.policy or brain.resource_policy)
        self.writer = writer  # BEFORE any codec allocation/return can fail.
        payload = writer.encode({"context": {key: value for key, value in self.context.items() if key != "before_parameters"},
            "cursor": self.cursor, "continuation": self.continuation, **rng, "activityClock": self._clock.snapshot()})
        sampled = int(self.cursor.generated.shape[1]) - self.cursor.input_length
        published = self.cursor.emission_start - self.cursor.input_length
        frontier = {"checkpointId": self.identifier, "turnId": self.context["turn_id"], "inputSha256": self.context["input_sha256"],
            "lastStreamSequence": self.worker["lastStreamSequence"], "sampledTokens": sampled, "publishedTokens": published,
            "phase": self.cursor.frontier_kind, "exactSupportedResume": True}
        record = {"format": self.store.format, "version": 2, "brainId": brain.brain_id, "checkpointId": self.identifier,
            "status": "suspended", "bindingId": binding, "binding": binding_state, "phase": self.phase, "frontier": frontier,
            "minimumContextTokens": self.cursor.minimum_context_tokens(), "journal": diagnostic, "files": writer.files, "payload": payload,
            "worker": self.worker, "presentation": {"input": self.context["clean"], "publishedText": self.worker["publishedText"],
                "actions": self.worker["actions"], "inputReceipt": self.context["admitted_input"]},
            "backend": str(brain.device), "runtimeCompatibility": compatibility,
            "neuralFiles": _ordinary_neural_files(brain, binding_state)}
        self.record, self.payload, self.files = record, payload, writer.files
        from .root_metadata_publication import _bound
        # Same actual actor owns the reservation attempt before RETURN. Any
        # unknown lower admission stays reachable in actor.error/its original
        # traceback and refuses recapture; it is never replaced by new quota.
        self._metadata_admission["started"] = True
        try:
            self._metadata_lease = (self.store.policy or brain.resource_policy).reserve_ram(
                _bound(record) * 3 + 262144, "ordinary original finalizer capsule metadata")
        except BaseException as error:
            self._metadata_admission["error"] = error
            raise
        from .ultra_execution_sources import fingerprint
        self._record_fingerprint = fingerprint(record)
        encoded = canonical(record)
        self.record_sha, self._record_bytes = hashlib.sha256(encoded).hexdigest(), len(encoded)
        (self.store.policy or brain.resource_policy).require_disk(self._record_bytes + 65536, "ordinary finished continuation descriptor")
        atomic_write_json(self.directory / ("m-" + self.record_sha + ".json"), record)
        # Seal all new directory entries before Root can name this capsule.
        from .ultra_state_store import _Directory
        with _Directory.root(self.directory / "diagnostic") as directory: directory.fsync()
        with _Directory.root(self.directory) as directory: directory.fsync()
        with _Directory.root(self.store.root) as directory: directory.fsync()
        self.receipt.stage(record)
        self._capture_done = True
        return record

    def _proof_record(self, proof, root):
        from .root_metadata_publication import RootMetadataPublication
        if type(proof) is not RootMetadataPublication or proof.root is not root: raise ValueError("capsule has no actual Root FILE proof")
        proof.require(root.engine_path)
        metadata = proof.metadata
        if root is self.brain:
            if metadata.get("native_execution") != self.record: raise ValueError("Root selected another original capsule")
            if metadata.get("mutable_state") != self.record["binding"]["mutable"]:
                raise ValueError("capsule and learned MSS are not the same selected Root")
        else:
            from .connected_execution import _digest
            entries = metadata.get("connected_executions", {}).get("entries", ())
            matches = [value for value in entries if value.get("id") == self.session.entry["id"]]
            if (len(matches) != 1 or matches[0] != self.session.entry or matches[0].get("resumeCheckpointId") != self.identifier
                    or matches[0].get("resumeManifestSha256") != _digest(self.record)
                    or matches[0].get("resumeEnginePath") != self.brain.engine_path.relative_to(self.root.storage_path).as_posix()):
                raise ValueError("inherited capsule lacks its actual globally selected original Root queue")
        return metadata

    def acknowledge_root(self, proof):
        self.require(); self._proof_record(proof, self.root)
        self.root_selected = True
        # Root metadata selection is not itself a directory durability ACK.
        if not self.durable:
            _sync_ordinary_root(proof)
            self.durable = True
        self.receipt.committed(proof)

    def publish_inherited_root(self, session):
        self.require()
        if session is not self.session or self.root is self.brain or not self.child_staged or not self.derived:
            raise ValueError("global capsule continuation has another actual inherited owner")
        if self._busy: raise RuntimeError("ordinary Root capsule publication is already active")
        self.saving, self._busy = self.root, True
        try:
            with self.scope.source_reader.admission_guard(self.cursor): self.root.save()
        finally: self.saving, self._busy = None, False
        return self.finish()

    def finish(self, *, retry_root=False):
        if self._busy: raise RuntimeError("ordinary capsule cannot reenter its publication/retirement")
        self._busy = True
        try: return self._finish(retry_root=retry_root)
        finally: self._busy = False

    def _finish(self, *, retry_root=False):
        self.require()
        observation = self.root_observation
        if observation is None: raise RuntimeError("ordinary capsule retains its incomplete original preparation")
        if not observation.acknowledged:
            fate = observation.resolve_fate()
            if (retry_root and fate in ("old", "not-attempted") and self.session is not None and self.child_staged
                    and self.session.entry.get("resumeCheckpointId") == self.identifier):
                if fate == "old":
                    observation.retire_old()  # Same genuine OLD rollback/FD/RAM ACK, not raw release.
                    self._observers.close(); self._observers = ExitStack()
                    from .root_metadata_publication import observe_root_metadata_publication
                    self.root_observation = self._observers.enter_context(observe_root_metadata_publication(self.root, self.acknowledge_root))
                self._busy = False  # Handoff to the SAME typed Root-only suffix, with no callback between.
                return self.publish_inherited_root(self.session)  # Root publication ONLY; never child/cursor replay.
            if fate != "selected":
                raise RuntimeError("ordinary capsule keeps its original source until the actual Root fate is selected")
            observation.retry_notification()  # ONLY original callback, never Save/finisher/generation.
        if not self.root_selected or not self.durable: raise RuntimeError("ordinary capsule has no actual durable Root handoff")
        if not self.derived:
            with self.scope.source_reader.admission_guard(self.cursor): self.store._publish(self.directory, self.record)
            self.derived = True
        self._observers.close()
        if self._metadata_lease is not None:
            self._metadata_lease.release(); self._metadata_lease = None
        self.active = False
        for owner in (self.brain, self.root):
            if owner.__dict__.get(_ORDINARY_SLOT) is self: owner.__dict__.pop(_ORDINARY_SLOT)
        self.receipt.ready()
        from .chat_output_custody import settle_chat_output_checkpoint
        settle_chat_output_checkpoint(self.scope, self.receipt)
        return self.record

    def classify_unselected(self):
        """Closed known-no-Root DATA before abandoning extra bookkeeping.

        No rename/delete, no fabricated empty manifest, no UNKNOWN salvage.
        The classification never authorizes restore, execution or cleanup.
        """
        self.receipt.require_abandon_prepared(self.scope, self.cursor)
        info = self.directory.lstat()
        if self.directory.is_symlink() or (info.st_dev, info.st_ino) != self._directory_identity:
            raise ValueError("unselected evidence is not the original created directory")
        layout = _unselected_layout(self.directory)
        if self._unselected_layout is None: self._unselected_layout = layout
        elif layout != self._unselected_layout: raise ValueError("unselected evidence cannot replace its original directory census")
        count, names, _signature = layout
        from .basic_batch_snapshot import _known_ram_refusal
        if self._unselected_lease is None and self._unselected_error is not None and not _known_ram_refusal(self._unselected_error, self.scope.policy):
            raise RuntimeError("unselected evidence retains its unknown original metadata admission") from self._unselected_error
        if self._unselected_lease is None:
            if self._unselected_admitting: raise RuntimeError("unselected evidence admission cannot reenter")
            self._unselected_admitting = True
            byte_count, purpose = 65536 + count * 2048 + names * 16, "inert original checkpoint evidence census"
            try: self._unselected_lease = self.scope.policy.reserve_ram(byte_count, purpose)
            except BaseException as error:
                self._unselected_error = error
                # Exact canonical pre-return custody, never another reserve
                # after a real lower grant whose RETURN ACK was lost.
                from .offload import ResourcePolicy, _PolicyResourceLease
                from .shared_resource_ledger import SharedAllocationLease
                trace = error.__traceback__
                while trace is not None:
                    frame = trace.tb_frame
                    if (frame.f_code is ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is self.scope.policy
                            and frame.f_locals.get("estimated_bytes") == byte_count and frame.f_locals.get("operation") == purpose):
                        lower = frame.f_locals.get("lease")
                        if type(lower) is _PolicyResourceLease: lower = lower._lease
                        if (type(lower) is SharedAllocationLease and lower.kind == "ram"
                                and lower.ledger is self.scope.policy.shared_ledger): self._unselected_lease = lower
                    trace = trace.tb_next
                raise
            finally: self._unselected_admitting = False
            self._unselected_error = None
        if _unselected_layout(self.directory) != layout: raise ValueError("unselected evidence changed across census admission")
        files = _unselected_census(self.directory)
        marker = {"format": UNSELECTED_FORMAT, "version": 1, "brainId": self.store.brain_id, "checkpointId": self.identifier,
            "origin": {"brainId": self.brain.brain_id, "rootBrainId": self.root.brain_id, "turnId": self.context["turn_id"],
                "originalRequestId": self.scope.request_id, "inputSha256": self.context["input_sha256"]}, "files": files}
        if self._unselected_manifest is None: self._unselected_manifest = marker
        elif self._unselected_manifest != marker: raise ValueError("unselected evidence cannot rebase its original census")
        expected = hashlib.sha256(canonical(marker)).hexdigest()
        target = self.directory / UNSELECTED_FILE
        if target.exists():
            from .ultra_whole_brain_catalog import _owned_fd
            with _owned_fd(self.directory, UNSELECTED_FILE, len(canonical(marker))) as fd:
                sha = hashlib.sha256()
                while True:
                    part = os.read(fd, 32768)
                    if not part: break
                    sha.update(part)
                if sha.hexdigest() != expected: raise ValueError("unselected evidence marker conflicts")
        else:
            self.scope.policy.require_disk(len(canonical(marker)) + 65536, "inert original checkpoint evidence marker")
            if (_unselected_layout(self.directory) != layout or _unselected_census(self.directory) != files
                    or hashlib.sha256(canonical(marker)).hexdigest() != expected):
                raise ValueError("unselected evidence changed during marker admission")
            atomic_write_json(target, marker)
        from .ultra_state_store import _Directory
        with _Directory.root(self.directory) as directory: directory.fsync()
        if (_unselected_census(self.directory) != files or hashlib.sha256(canonical(marker)).hexdigest() != expected):
            raise ValueError("unselected evidence changed after classification")
        return marker


def ordinary_finalization_publication(brain):
    value = brain.__dict__.get(_ORDINARY_SLOT)
    if value is None: return None
    if type(value) is not OrdinaryFinalizationPublication or value not in _ORDINARY_PUBLICATIONS:
        raise ValueError("ordinary continuation slot has no actual private publication")
    value.require()
    return value


def ordinary_execution_metadata(brain, metadata):
    """Actual ordinary Save hook. Metadata DATA never issues a publisher."""
    staged = _MINI_VISIBLE_STAGE.get()
    if staged is not None:
        owner, capture = staged
        if brain is not owner:
            raise ValueError("Mini cursor Save changed its original loaded owner")
        metadata["native_execution"] = capture(metadata)
        return
    publication = ordinary_finalization_publication(brain)
    if publication is not None:
        if publication.saving is not brain: raise RuntimeError("only the original capsule may enter its Save suffix")
        if publication.brain is brain: metadata["native_execution"] = publication.bound_record(brain)
        return
    # Preserve only a still-matching selected capsule, never stale suspended
    # authority after another learned save. Historical files remain untouched.
    selected = brain.engine_path / "brain.json"
    if not selected.is_file(): return
    store = ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy)
    previous = store._read(selected).get("native_execution")
    if previous is None: return
    current = store.current(previous.get("checkpointId"))
    if current is None: return
    if current["status"] != "suspended": return  # A later Save must not shadow a new checkpoint with old terminal history.
    from .chat_finalization import NativeChatFinalizationCursor, _SLOT, _ISSUED
    cursor = brain.__dict__.get(_SLOT)
    if type(cursor) is NativeChatFinalizationCursor and cursor in _ISSUED and cursor._state == "finishing":
        restored = cursor._verified_restore
        if restored is not None:
            restored.require_bound(cursor, brain, cursor.context)
            if restored.manifest["checkpointId"] == current["checkpointId"]:
                completed = {**current, "status": "completed"}
                sha = hashlib.sha256(canonical(completed)).hexdigest()
                atomic_write_json(store.root / current["checkpointId"] / ("m-" + sha + ".json"), completed)
                metadata["native_execution"] = completed
                return restored.ordinary_completion_publication(completed)
    if current.get("bindingId") == binding_for(brain, current["frontier"]["turnId"]): metadata["native_execution"] = current


class _StandardInheritedRestoreAcknowledgement:
    """Only actual successful Store restore issues original-source membership."""
    def __init__(self, key, source, store, brain, manifest, payload, reader, journal):
        if key is not _STANDARD_RESTORE_KEY: raise ValueError("Standard restore acknowledgement is Store-private")
        self.key, self.source, self.store, self.brain = key, source, store, brain
        self.manifest, self.payload, self.reader, self.journal = manifest, payload, reader, journal
        self.active, self.transferred, self.closed = True, False, False
        _STANDARD_RESTORES.add(self)

    def close_untransferred(self):
        if self.transferred or self.closed: return
        self.reader.close()
        self.journal.close()
        self.closed = True


def require_standard_restore_acknowledgement(value, source, *, bound=False):
    from .connected_execution_owner import StandardInheritedSourceBinding
    if (type(source) is not StandardInheritedSourceBinding or type(value) is not _StandardInheritedRestoreAcknowledgement
            or value not in _STANDARD_RESTORES or value.key is not _STANDARD_RESTORE_KEY or value.source is not source
            or value.closed or value.store is not source.store or value.brain is not source.brain
            or value.payload.get("context", {}).get("before_parameters") is not value.journal
            or value.payload.get("cursor") is None):
        raise ValueError("Standard original-source membership has no actual Store acknowledgement")
    source.require_restore(value.store, value.brain, value.manifest)
    if not bound and not value.active:
        raise ValueError("Standard inherited restoration acknowledgement is outside the actual Store entry")
    return value


class _FinalizationRestoreSourcePermit:
    """Only the validated synchronous Store entry may prepare a source reader."""
    def __init__(self, key, store, brain, manifest):
        if key is not _FINALIZATION_SOURCE_KEY or store.__dict__.get("_finalization_source_permit") is not None:
            raise ValueError("finalization source permit needs its actual non-reentrant Store entry")
        self.store, self.brain, self.manifest = store, brain, manifest
        self.scope, self.active, self.transferred, self.retained = None, True, False, False
        _FINALIZATION_SOURCES.add(self)
        store.__dict__["_finalization_source_permit"] = self

    def require(self):
        if (self not in _FINALIZATION_SOURCES or not self.active
                or self.store.__dict__.get("_finalization_source_permit") is not self):
            raise ValueError("finalization source has no actual active verified Store entry")

    def require_source(self, scope):
        if (self not in _FINALIZATION_SOURCES or self.scope is not scope or self.brain is not scope.brain
                or self.store is not scope.store or self.manifest is not scope.manifest
                or not (self.active and self.store.__dict__.get("_finalization_source_permit") is self
                    or self.transferred or self.retained)):
            raise ValueError("finalization byte source lost its actual selected Store custody")

    def retire(self):
        self.active = self.transferred = self.retained = False
        self.scope = self.brain = self.store = self.manifest = None


class _VerifiedFinalizationRestore:
    """Runtime receipt issued only by the verified Store.restore path."""
    def __init__(self, key, store, brain, manifest, payload, reader, *, source_scope=None, journal=None, runtime_started_at=None):
        if key is not _FINALIZATION_RESTORE_KEY:
            raise ValueError("completed frontier bind requires actual Store restore custody")
        self.store, self.brain, self.manifest, self.payload = store, brain, manifest, payload
        self.cursor, self.context = payload["cursor"], payload["context"]
        self.reader = reader
        self.source_scope, self.journal, self.runtime_started_at = source_scope, journal, runtime_started_at
        self.previous_metadata = None
        self._ordinary_completion = None
        self.active, self.bound = True, False
        _FINALIZATION_RESTORES.add(self)

    def require(self, cursor, brain, context):
        if (self not in _FINALIZATION_RESTORES or not self.active or self.bound
                or self.cursor is not cursor or self.brain is not brain or self.context is not context
                or self.payload["cursor"] is not cursor or self.payload["context"] is not context):
            raise ValueError("completed frontier bind lost its actual verified Store restore receipt")

    def require_bound(self, cursor, brain, context):
        if (self not in _FINALIZATION_RESTORES or self.active or not self.bound
                or self.cursor is not cursor or self.brain is not brain or self.context is not context):
            raise ValueError("completed frontier has no settled verified Store restore receipt")

    def transfer_cursor_lifetime(self):
        self.require_bound(self.cursor, self.brain, self.context)
        # The verified brain/request slot now owns this exact finalizer. The
        # reader still owns the decoded SQL/page sources until the existing
        # session disposes them AFTER its child finisher, but must not close
        # the outer root finisher itself halfway through that publication.
        from .ultra_execution_tensor_reader import UltraExecutionStateReader
        if type(self.reader) not in (ExecutionStateReader, UltraExecutionStateReader):
            raise ValueError("completed frontier has an unknown execution reader lifetime")
        if sum(value is self.cursor for value in self.reader._owners) != 1:
            raise ValueError("completed frontier lost its one decoded cursor lifetime")
        self.reader._owners[:] = [value for value in self.reader._owners if value is not self.cursor]

    def stage_ordinary_completion_result(self, result, scope, permit):
        """Retain the ACTUAL finisher's result before its first Root write.

        This is post-learning DATA custody under the already admitted output
        lease, not a new finisher, Source fingerprint or model permission.
        """
        from .chat_output_custody import _json_profile
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        self.require_bound(self.cursor, self.brain, self.context)
        self.cursor.require(self.brain, self.context); permit.require()
        if (self._ordinary_completion is not None or self.cursor.inherited_session is not None
                or self.cursor._state != "finishing" or self.cursor._phase != "finishing"
                or permit.scope is not scope or scope.permit is not permit or permit.finalization_cursor is not self.cursor
                or self.cursor.origin is not scope or scope.root is not self.brain or scope.brain is not self.brain
                or scope.result is not None or scope.custodian is not None or scope.retirement_required
                or type(result) is not dict or result.get("brainId") != self.brain.brain_id
                or result.get("turnCommitted") is not True):
            raise ValueError("ordinary completion lost its same admitted original finisher/result")
        upper = permit.lease
        if type(upper) is not _PolicyResourceLease or type(upper._lease) is not SharedAllocationLease:
            raise ValueError("ordinary completion needs its actual original output RAM lease")
        lower = upper._lease
        state = {"result": result, "scope": scope, "permit": permit, "thread": threading.get_ident(),
            "record": None, "observer": None, "root_file": None, "durable": False, "busy": False, "admitting": False,
            "semantic": None, "signature": None, "allocation": None, "metadata_returned": False,
            "store_finished": False, "materialized": False, "acknowledged": False,
            "basic_operation": None, "basic_session": None, "basic_parent": None}
        self._ordinary_completion = state  # Custody BEFORE any fallible seal/ledger operation.
        scope.pressure = permit.pressure = True
        keys = tuple(key for key in result if key not in ("metrics", "runtimeCard"))
        state["semantic"] = tuple((key, result[key]) for key in keys)
        state["signature"] = _json_profile(state["semantic"])[0]
        expected = (permit.policy.shared_resource_owner_id, "ram", permit.bytes, lower.ledger.pid, lower.ledger.session)
        with lower.ledger._transaction() as database:
            row = database.execute("SELECT owner,kind,bytes,state,pid,session FROM leases WHERE token=?", (lower.token,)).fetchone()
        if (lower.kind != "ram" or lower.ledger is not permit.policy.shared_ledger or row is None
                or (row[0], row[1], row[2], row[4], row[5]) != expected or row[3] != "pending"):
            raise ValueError("ordinary completion lost its same pending RAM token/ledger owner")
        state["allocation"] = (upper, lower, lower.ledger, lower.token, expected)
        from .basic_learning import basic_domain_for_brain, _current_brain_operation, _SESSION
        domain = basic_domain_for_brain(self.brain)
        if domain is not None:
            operation = _current_brain_operation(self.brain, domain)
            if operation is None or operation.request[2] is None:
                raise ValueError("ordinary Basic completion has no original actual Root learning operation")
            state["basic_operation"], state["basic_parent"], state["basic_session"] = operation, operation.request[2], _SESSION.get()
        self.require_completion_custody(scope, permit)
        return self

    def require_completion_custody(self, scope, permit):
        state = self._ordinary_completion
        self.require_bound(self.cursor, self.brain, self.context)
        from .chat_output_custody import ChatOutputMaterializationPermit, _PERMITS, _context_signature
        if (state is None or state["scope"] is not scope or state["permit"] is not permit
                or state["thread"] != threading.get_ident() or type(permit) is not ChatOutputMaterializationPermit
                or permit not in _PERMITS or not permit.active or scope.permit is not permit
                or permit.finalization_cursor is not self.cursor or permit.context is not self.context
                or permit.inherited_finish is not None or self.cursor.inherited_session is not None
                or self.cursor._verified_restore is not self or self.cursor.origin is not scope
                or permit.policy is not self.brain.resource_policy or permit.policy is not scope.policy
                or permit.signature != _context_signature(self.brain, self.context)
                or scope.root is not self.brain or scope.brain is not self.brain or scope.retirement_required):
            raise ValueError("ordinary completion lost its exact original post-learning result custody")
        scope.require()
        self.cursor._require_identity(self.brain, self.context)  # NO failed->finishing permission.
        self.require_completion_result()
        allocation = state["allocation"]
        if allocation is None: raise ValueError("ordinary completion has no original admitted RAM witness")
        upper, lower, ledger, token, expected = allocation
        if (permit.lease is not upper or upper._lease is not lower or lower.ledger is not ledger
                or lower.token != token or permit.bytes != expected[2]
                or permit.result is not None and permit.result is not state["result"]
                or scope.result is not None and scope.result is not state["result"]):
            raise ValueError("ordinary completion cannot replace its original result/lease/token")
        with ledger._transaction() as database:
            row = database.execute("SELECT owner,kind,bytes,state,pid,session FROM leases WHERE token=?", (token,)).fetchone()
        if row is None:
            if not (state["materialized"] and permit.allocated and lower.allocated and scope.result is state["result"]):
                raise ValueError("ordinary completion has no exact held allocation acknowledgement")
        elif (row[0], row[1], row[2], row[4], row[5]) != expected or row[3] not in ("pending", "allocated"):
            raise ValueError("ordinary completion changed its actual original RAM ledger state")
        return self

    def require_completion_result(self):
        from .chat_output_custody import _json_profile
        state = self._ordinary_completion
        if state is None or state["semantic"] is None or state["signature"] is None:
            raise ValueError("ordinary completion has no retained semantic result seal")
        result, semantic = state["result"], state["semantic"]
        if (tuple(key for key in result if key not in ("metrics", "runtimeCard")) != tuple(key for key, _value in semantic)
                or any(result[key] is not value for key, value in semantic)
                or _json_profile(semantic)[0] != state["signature"]):
            raise ValueError("ordinary completion changed its original post-learning result/provenance")
        return result

    @contextmanager
    def completion_admission_guard(self):
        state = self._ordinary_completion
        self.require_completion_custody(state["scope"], state["permit"])
        if state["busy"] or state["admitting"]: raise RuntimeError("ordinary retained result cannot reenter publication/review")
        state["admitting"] = True
        try:
            yield self
            self.require_completion_custody(state["scope"], state["permit"])
        finally: state["admitting"] = False

    def finish_completion_metadata(self, result):
        state = self._ordinary_completion
        self.require_completion_custody(state["scope"], state["permit"])
        if result is not state["result"]: raise ValueError("ordinary completion metadata cannot replace its original result")
        if not state["metadata_returned"]:
            returned = self.brain._finish_chat_result_metadata(result)
            if returned is not result: raise ValueError("ordinary completion metadata returned another result")
            self.require_completion_custody(state["scope"], state["permit"])
            state["metadata_returned"] = True
        return result

    def _require_selected_completion(self):
        state = self._ordinary_completion
        self.require_completion_custody(state["scope"], state["permit"])
        observer = state["observer"]
        if observer is None or observer.resolve_fate() != "selected":
            raise RuntimeError("original completion retains its unselected/unknown Root attempt; no finisher replay is permitted")
        observer.retry_notification()  # ONLY the original FILE-data observer, never Save/learning.
        if not observer.acknowledged or not state["durable"]:
            raise RuntimeError("original completion has no selected durable Root observer acknowledgement")
        self.require_current_completion_root()

    def require_current_completion_root(self):
        """Historical FILE fate is not current-parent cleanup authority."""
        state = self._ordinary_completion
        expected = state["root_file"]
        if expected is None: raise ValueError("original completion lost its actual Root file binding")
        from .ultra_whole_brain_catalog import _owned_fd
        with _owned_fd(self.brain.engine_path, "brain.json", expected[0]) as descriptor:
            digest = hashlib.sha256()
            while True:
                part = os.read(descriptor, 32768)
                if not part: break
                digest.update(part)
            if digest.hexdigest() != expected[1]:
                raise ValueError("ordinary completion is not the SAME currently selected original Root")

    def acknowledge_completion_result(self):
        state = self._ordinary_completion
        self._require_selected_completion()
        result = self.require_completion_result()
        if not state["metadata_returned"]: raise RuntimeError("ordinary completion has not returned its original result metadata")
        self.require_current_completion_root()
        if not state["store_finished"]:
            self.store.finish(self.manifest["checkpointId"], turn_id=self.context["turn_id"])
            self.require_completion_custody(state["scope"], state["permit"])
            state["store_finished"] = True
        if not state["materialized"]:
            state["permit"].materialized(result)
            state["materialized"] = True  # SAME real allocation RETURN before cursor ACK.
        self.cursor.acknowledge_ordinary_completion(self, result)
        state["acknowledged"] = True
        state["scope"].pressure = state["permit"].pressure = False
        return result

    def require_completion_terminal_ack(self, cursor, result):
        state = self._ordinary_completion
        self.require_completion_custody(state["scope"], state["permit"])
        if (cursor is not self.cursor or result is not state["result"] or not state["metadata_returned"]
                or not state["store_finished"] or not state["materialized"] or not state["durable"]
                or state["observer"] is None or not state["observer"].acknowledged
                or state["scope"].result is not result or state["permit"].result is not result
                or not state["permit"].allocated):
            raise ValueError("ordinary completion terminal ACK has no exact selected result/allocation fate")
        return self

    def resume_ordinary_completion(self):
        state = self._ordinary_completion
        self.require_completion_custody(state["scope"], state["permit"])
        if state["acknowledged"] and self.cursor._state == "committed": return state["result"]
        if state["busy"] or state["admitting"] or self.cursor._phase is not None:
            raise RuntimeError("ordinary completion cannot stack/reenter its original publication suffix")
        state["busy"] = True
        try:
            self._require_selected_completion()
            # Reconcile only the ORIGINAL Basic operation/parent cleanup. No
            # fresh Step, private RNG, save, beforeimage or Source is issued.
            operation, session, parent = (state[name] for name in ("basic_operation", "basic_session", "basic_parent"))
            if operation is not None:
                from .basic_learning import _retired_outer_parent
                if not _retired_outer_parent(parent, self.brain, operation.domain) and parent.reconcile_publication() is None:
                    raise RuntimeError("selected completion cannot roll back an original Basic operation with no actual selected Root fate")
                operation.retry_cleanup()
                from .basic_learning import reconcile_basic_publication
                reconcile_basic_publication(self.brain)
                from .basic_outer_fate import require_basic_outer_retired
                require_basic_outer_retired(parent, self.brain, operation.domain)
                if session is not None: session.retry_cleanup()
                self.require_current_completion_root()
            result = self.finish_completion_metadata(state["result"])
            return self.acknowledge_completion_result()
        finally: state["busy"] = False

    @contextmanager
    def ordinary_completion_publication(self, record):
        """The original restored finisher consumes its capsule in Root DATA.

        This observer proves only exact Root selection/directory durability;
        it never replays a finisher or supplies model execution permission.
        The actual helper retains it on UNKNOWN/consumer ACK loss.
        """
        self.require_bound(self.cursor, self.brain, self.context)
        state = self._ordinary_completion
        if state is None or state["observer"] is not None or state["record"] is not None:
            raise RuntimeError("original completion needs its same preallocated result/Root attempt")
        self.require_completion_custody(state["scope"], state["permit"])
        state["record"] = record  # BEFORE any observer/writer callback.
        from .root_metadata_publication import observe_root_metadata_publication, RootMetadataPublication
        def acknowledged(proof):
            if (self not in _FINALIZATION_RESTORES or self._ordinary_completion is not state
                    or type(proof) is not RootMetadataPublication or state["observer"].proof() is not proof
                    or proof.root is not self.brain):
                raise ValueError("completed capsule has no original Store/Root observer")
            proof.require(self.brain.engine_path)
            if proof.metadata.get("native_execution") != state["record"]:
                raise ValueError("Root selected another original capsule completion")
            actual = (proof.expected[0], proof.canonical_sha256)
            if state["root_file"] is None: state["root_file"] = actual
            elif state["root_file"] != actual: raise ValueError("original completion cannot replace its published Root file binding")
            self.require_completion_custody(state["scope"], state["permit"])
            if not state["durable"]:
                _sync_ordinary_root(proof); state["durable"] = True
        with observe_root_metadata_publication(self.brain, acknowledged) as observer:
            state["observer"] = observer
            yield observer


def ordinary_completion_owner(cursor):
    """Closed original Store receipt lookup, never a failed-cursor grant."""
    from .chat_finalization import NativeChatFinalizationCursor, _ISSUED
    if type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED or cursor._closed: return None
    value = cursor._verified_restore
    if value is None: return None
    if type(value) is not _VerifiedFinalizationRestore or value not in _FINALIZATION_RESTORES:
        raise ValueError("ordinary completion has no actual private Store restoration")
    value.require_bound(cursor, cursor.brain, cursor.context)
    if cursor.inherited_session is not None or cursor.brain.config.hardware_tier == "ultra-workstation": return None
    return value if value._ordinary_completion is not None else None


def stage_ordinary_completion_result(brain, context, result):
    """Only the actual original finisher may bind its result before Save."""
    from .chat_finalization import NativeChatFinalizationCursor, _ISSUED, _SLOT
    cursor = brain.__dict__.get(_SLOT)
    if (type(cursor) is not NativeChatFinalizationCursor or cursor not in _ISSUED
            or cursor._verified_restore is None or cursor.inherited_session is not None
            or brain.config.hardware_tier == "ultra-workstation"): return None
    from .brain import AdaptiveBrain
    import sys
    caller = sys._getframe(1)
    if (caller.f_code is not AdaptiveBrain._finish_chat_admitted.__code__
            or caller.f_locals.get("self") is not brain or caller.f_locals.get("context") is not context
            or caller.f_locals.get("result") is not result):
        raise ValueError("ordinary completion result was not produced by the original admitted finisher")
    from .chat_output_custody import chat_output_finalization_origin, require_chat_output_request
    scope = chat_output_finalization_origin(brain); require_chat_output_request(scope)
    receipt = cursor._verified_restore
    if type(receipt) is not _VerifiedFinalizationRestore or receipt not in _FINALIZATION_RESTORES:
        raise ValueError("ordinary completion result has no genuine Store restore receipt")
    return receipt.stage_ordinary_completion_result(result, scope, scope.permit)


class OrdinaryFinalizationCompletionPending(RuntimeError):
    def __init__(self, owner, cause):
        if type(owner) is not _VerifiedFinalizationRestore or owner not in _FINALIZATION_RESTORES:
            raise ValueError("ordinary completion pause has no actual original Store receipt")
        state = owner._ordinary_completion
        owner.require_completion_custody(state["scope"], state["permit"])
        self.owner, self.retirement_owner = owner, owner
        scope = state["scope"]
        # Existing Main result-materialization correlation ONLY. This is not
        # pre-learning raw-source integrity, a body or a Root commit grant.
        self.data = {"chatOutputSourcePending": True, "recoverable": True, "sourcePreserved": True,
            "neuralWorkRepeated": False, "brainId": scope.brain_id, "originalRequestId": scope.request_id,
            "originalMethod": scope.method, "turnId": scope.turn_id, "inputSha256": scope.input_sha256,
            "executionId": scope.execution_id, "resumeId": scope.resume_id, "stage": "result-materialization"}
        _ORDINARY_COMPLETION_PENDING.add(self)
        super().__init__("original learned result retains its completion publication: "
            + type(cause).__name__ + ": " + str(cause)[:256])


def ordinary_completion_pending(scope, cause):
    from .chat_output_custody import ChatOutputRequest, _SCOPES
    if (type(scope) is not ChatOutputRequest or scope not in _SCOPES or not scope.active
            or scope.retirement_required or scope.custodian is not None or scope.permit is None): return None
    owner = ordinary_completion_owner(scope.permit.finalization_cursor)
    if owner is None: return None
    try: owner.require_completion_custody(scope, scope.permit)
    except (ValueError, RuntimeError): return None  # Unqualified bytes/ownership are NEVER preserved-result routing.
    scope.pressure = scope.permit.pressure = True
    if type(cause) is OrdinaryFinalizationCompletionPending and cause in _ORDINARY_COMPLETION_PENDING and cause.owner is owner:
        return cause
    return OrdinaryFinalizationCompletionPending(owner, cause)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def binding_state_for(brain, turn_id, *, selected=None):
    # Runtime resource settings can change without changing these immutable
    # authoritative learned/control generations. No shape/model substitute.
    from .basic_execution_state import basic_execution_binding
    basic = basic_execution_binding(brain, turn_id)
    if basic is not None:
        return basic
    mount = getattr(brain, "_mini_connected_mount", None)
    if mount is not None:
        from .mini_connected_execution_selection import mini_connected_execution_runtime_sha256, mini_connected_execution_source
        from .trusted_backend_extensions import current_backend_fingerprint
        mount.require_owner()
        current = mount.checkpoint.selected_root
        source = current if selected is None else selected
        if (current["brain_id"] != brain.brain_id or source.get("brain_id") != brain.brain_id
                or source.get("architectureSha256") != current["architectureSha256"]
                or mount.checkpoint.decoder is not brain.decoder):
            raise ValueError("Connected Mini execution lost its mounted native source")
        body = {"brainId": brain.brain_id, "turnId": turn_id, "attentionEpoch": brain._attention_epoch(),
                "connectedMiniSourceSha256": mini_connected_execution_source(source),
                "connectedMiniRuntimeSha256": mini_connected_execution_runtime_sha256()}
        backend_fingerprint = current_backend_fingerprint()
        if backend_fingerprint is not None:
            body["trustedBackendExtensionsSha256"] = backend_fingerprint
        return body
    body = {"brainId": brain.brain_id, "turnId": turn_id,
        "mutable": brain.mutable_state_manifest,
        "coreSha256": brain.parameter_checksum(),
        "attentionEpoch": brain._attention_epoch()}
    if getattr(brain, "_mini_native_host", None) is not None:
        from .mini_application_checkpoint import mini_execution_runtime_sha256, mini_execution_source
        body["miniSource"] = mini_execution_source(brain, body["coreSha256"])
        body["miniRuntimeSha256"] = mini_execution_runtime_sha256()
    else:
        body["substrate"] = brain.memory.persistence_manifest
    from .trusted_backend_extensions import current_backend_fingerprint
    backend_fingerprint = current_backend_fingerprint()
    if backend_fingerprint is not None:
        body["trustedBackendExtensionsSha256"] = backend_fingerprint
    if not isinstance(body["mutable"], dict) or not isinstance(body.get("miniSource", body.get("substrate")), dict):
        raise ValueError("native suspension requires committed neural generation pointers")
    return body


def binding_for(brain, turn_id):
    return hashlib.sha256(canonical(binding_state_for(brain, turn_id))).hexdigest()


class ExecutionCheckpointStore:
    format = "omni-native-execution-checkpoint"

    def __init__(self, engine_path, brain_id, *, policy=None):
        self.engine = Path(engine_path)
        self.root = self.engine / ".execution"
        self.brain_id, self.policy = brain_id, policy

    def _root(self, create=False):
        if self.engine.is_symlink() or not self.engine.is_dir():
            raise ValueError("native execution root must be an existing private engine directory")
        if self.root.is_symlink():
            raise ValueError("native execution state cannot follow a symbolic link")
        if create:
            self.root.mkdir(mode=0o700, exist_ok=True)
        return self.root

    def _read(self, path):
        attempt = self.__dict__.get("_saved_origin_refusal_attempt")
        if attempt is not None:
            from .chat_saved_origin_refusal import read_saved_origin_metadata
            return read_saved_origin_metadata(attempt, self, path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("native execution metadata is not a regular file")
        reserve = getattr(self.policy, "reserve_ram", None)
        with reserve(path.stat().st_size * 12 + 65536, "native continuation metadata") if callable(reserve) else nullcontext():
            return read_json(path)

    def current(self, expected_id=None):
        root = self._root()
        pointer = root / "active.json"
        authoritative_ultra = None
        authoritative_ordinary = None
        metadata_path = self.engine / "brain.json"
        metadata = self._read(metadata_path) if metadata_path.is_file() else None
        if metadata is not None and metadata.get("format") == "omni-mini-connected-engine" and "connectedExecution" in metadata:
            from .mini_connected_application import _validate_root
            from .mini_connected_execution_selection import read_mini_connected_execution_manifest
            if self.policy is None:
                raise ValueError("Connected Mini cursor verification needs an admitted checkpoint reader")
            _validate_root(metadata, self.brain_id)
            manifest = read_mini_connected_execution_manifest(self.engine, metadata, self.policy)
            if expected_id is not None and manifest["checkpointId"] != expected_id:
                raise ValueError("Connected Mini cursor is not the requested Root-selected checkpoint")
            if self._read(metadata_path) != metadata:
                raise ValueError("Connected Mini cursor Root changed during its verification")
            return manifest
        if metadata is not None and metadata.get("native_execution") is not None:
            native = metadata["native_execution"]
            if (metadata.get("brain_id") != self.brain_id or (metadata.get("config") or {}).get("hardware_tier") == "ultra-workstation"
                    or type(native) is not dict or native.get("format") != self.format or native.get("version") != 2
                    or native.get("brainId") != self.brain_id or not re.fullmatch(r"[a-f0-9]{32}", str(native.get("checkpointId", "")))
                    or type(native.get("frontier")) is not dict or native["frontier"].get("checkpointId") != native["checkpointId"]
                    or native["frontier"].get("phase") != "native-chat-finalization-boundary" and not _mini_visible_generation(native)
                    or native.get("status") not in ("suspended", "completed", "stopped")):
                raise ValueError("ordinary Root has another actual finished execution selector")
            if native["status"] == "suspended":
                binding = native.get("binding", {})
                if (type(binding) is not dict or binding.get("mutable") != metadata.get("mutable_state")
                        or "basicSource" not in binding and "miniSource" not in binding
                            and binding.get("substrate") != (metadata.get("substrate") or {}).get("persistence")):
                    raise ValueError("ordinary capsule differs from its actual selected learned Root")
                if "miniSource" in binding:
                    from .mini_application_checkpoint import require_saved_mini_execution_source
                    require_saved_mini_execution_source(metadata, binding)
                if "basicSource" in binding:
                    from .basic_whole_brain_catalog import basic_catalog_data_digest
                    source = binding["basicSource"]
                    if (type(source) is not dict or set(source) != {"format", "version", "stateGeneration", "domainSha256"}
                            or source["format"] != "omni-basic-native-mss-execution-binding" or type(source["version"]) is not int
                            or source["version"] != 1 or "substrate" in binding
                            or source["stateGeneration"] != binding["mutable"].get("activeGeneration")
                            or source["domainSha256"] != basic_catalog_data_digest(metadata.get("basicNativeDomain"))):
                        raise ValueError("ordinary Basic capsule lost its original unified MSS domain")
            authoritative_ordinary = {"brainId": self.brain_id, "checkpointId": native.get("checkpointId"),
                "manifestSha256": hashlib.sha256(canonical(native)).hexdigest()}
        if getattr(self.policy, "hardware_tier", None) in (None, "ultra-workstation"):
            if metadata is not None:
                if (metadata.get("config") or {}).get("hardware_tier") == "ultra-workstation" and metadata.get("ultra_execution") is not None:
                    from .ultra_complete_state import validate_parent
                    from .ultra_execution_checkpoint import validate_ultra_manifest
                    validate_parent(metadata, self.brain_id)
                    native = metadata["ultra_execution"]
                    validate_ultra_manifest(native)
                    if (native["binding"].get("mutable") != metadata.get("mutable_state")
                            or native["binding"].get("substrate") != (metadata.get("substrate") or {}).get("persistence")):
                        raise ValueError("Ultra continuation differs from its authoritative complete parent")
                    authoritative_ultra = {"brainId": self.brain_id, "checkpointId": native["checkpointId"],
                        "manifestSha256": hashlib.sha256(canonical(native)).hexdigest()}
        authoritative = authoritative_ultra or authoritative_ordinary
        if not pointer.exists():
            if expected_id is not None and authoritative is None:
                raise ValueError("the requested native continuation does not exist")
            if authoritative is None: return None
            active = authoritative
        else:
            active = self._read(pointer)
            if authoritative_ultra is not None and active.get("checkpointId") != authoritative_ultra["checkpointId"]:
                active = authoritative_ultra
            if authoritative_ordinary is not None:
                selected = authoritative_ordinary
                if (active.get("checkpointId") == selected["checkpointId"] and re.fullmatch(r"[a-f0-9]{64}", str(active.get("manifestSha256", "")))):
                    derived = self._read(root / selected["checkpointId"] / ("m-" + active["manifestSha256"] + ".json"))
                    if (hashlib.sha256(canonical(derived)).hexdigest() == active["manifestSha256"]
                            and same_execution_source(derived, metadata["native_execution"])
                            and metadata["native_execution"]["status"] == "suspended"):
                        selected = active  # SAME source's worker/terminal DATA, never resurrection.
                active = selected
        identifier, digest = active.get("checkpointId"), active.get("manifestSha256")
        if (active.get("brainId") != self.brain_id or not isinstance(identifier, str)
                or not re.fullmatch(r"[a-f0-9]{32}", identifier) or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest) or expected_id is not None and identifier != expected_id):
            raise ValueError("native continuation has a different owner or checkpoint identity")
        directory = root / identifier
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("native continuation directory is invalid")
        if (directory / UNSELECTED_FILE).exists() or (directory / UNSELECTED_FILE).is_symlink():
            raise ValueError("known-unselected checkpoint evidence is inert, never a continuation grant")
        if (directory / "PASSIVE.json").exists() or (directory / "PASSIVE.json").is_symlink():
            raise ValueError("passive execution history preserves original DATA, never a continuation grant")
        value = self._read(directory / ("m-" + digest + ".json"))
        if (hashlib.sha256(canonical(value)).hexdigest() != digest or value.get("format") != self.format
                or value.get("version") not in (2, 3) or value.get("brainId") != self.brain_id
                or value.get("checkpointId") != identifier or value.get("status") not in {"suspended", "completed", "stopped"}):
            raise ValueError("native continuation manifest checksum or format is invalid")
        if value.get("version") == 3:
            from .ultra_execution_checkpoint import validate_ultra_manifest
            validate_ultra_manifest(value)
        if value.get("status") == "suspended" and value.get("binding", {}).get("basicSource") is not None:
            from .basic_execution_state import validate_basic_cursor_identity
            validate_basic_cursor_identity(value, metadata)
        frontier, worker, presentation = value.get("frontier"), value.get("worker"), value.get("presentation")
        if value.get("runtimeCompatibility") is not None:
            from .execution_compatibility import validate_execution_compatibility
            validate_execution_compatibility(value["runtimeCompatibility"])
        if (not isinstance(frontier, dict) or not isinstance(worker, dict) or not isinstance(presentation, dict)
                or frontier.get("checkpointId") != identifier or frontier.get("exactSupportedResume") is not True
                or frontier.get("phase") not in {"native-text-token-boundary", "native-private-search-boundary", "native-chat-finalization-boundary"}
                or not isinstance(frontier.get("turnId"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", frontier["turnId"])
                or not isinstance(frontier.get("inputSha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", frontier["inputSha256"])
                or any(type(frontier.get(key)) is not int or not 0 <= frontier[key] <= (1 << 53) - 1
                    for key in ("lastStreamSequence", "sampledTokens", "publishedTokens"))
                or frontier["publishedTokens"] > frontier["sampledTokens"]
                or type(value.get("minimumContextTokens")) is not int or value["minimumContextTokens"] < 0
                or worker.get("brainId") != self.brain_id or worker.get("turnId") != frontier["turnId"]
                or worker.get("lastStreamSequence") != frontier["lastStreamSequence"]
                or not isinstance(presentation.get("input"), str) or not isinstance(presentation.get("publishedText"), str)
                or worker.get("publishedText") != presentation["publishedText"] or worker.get("actions") != presentation.get("actions")
                or not isinstance(presentation.get("actions"), list)
                or self._presentation_input_sha256(presentation) != frontier["inputSha256"]):
            raise ValueError("native continuation frontier/presentation ownership is invalid")
        return value

    @staticmethod
    def _presentation_input_sha256(presentation):
        from .native_audio_chat import observed_input_sha256
        raw = presentation.get("inputReceipt")
        audio = raw.get("nativeAudioInput") if isinstance(raw, dict) else None
        return observed_input_sha256({"content": presentation["input"], **({"native_audio_input": audio} if audio is not None else {})})

    def _publish(self, directory, value):
        digest = hashlib.sha256(canonical(value)).hexdigest()
        # New immutable metadata first, one pointer replacement last. A crash
        # cannot make an old pointer refer to overwritten manifest contents.
        target = directory / ("m-" + digest + ".json")
        if self.policy is not None:
            self.policy.require_disk(len(canonical(value)) + 65536, "native continuation metadata commit")
        if not target.exists():
            atomic_write_json(target, value)
        atomic_write_json(self.root / "active.json", {"brainId": self.brain_id,
            "checkpointId": value["checkpointId"], "manifestSha256": digest})
        return value

    def _capture_generation(self, brain, context, cursor, phase, worker_state, journal, continuation,
                            directory, identifier, activity_clock, compatibility, rng_owner, *, selected=None, cancelled=None):
        binding_state = binding_state_for(brain, context["turn_id"], selected=selected)
        binding = hashlib.sha256(canonical(binding_state)).hexdigest()
        if "miniSource" in binding_state:
            from .mini_application_checkpoint import require_saved_mini_execution_source
            require_saved_mini_execution_source(self._read(self.engine / "brain.json") if selected is None else selected, binding_state)
        connected_files = None
        connected_best_work = None
        if "connectedMiniSourceSha256" in binding_state:
            if selected is None:
                raise ValueError("Connected Mini execution must capture against its staged Root selection")
            # The Root transaction already staged these exact immutable roles;
            # there is no synthetic single dense core for the connected graph.
            from .mini_connected_execution_selection import mini_connected_execution_neural_files
            from .mini_connected_best_work import mini_connected_best_work_settings
            connected_files = mini_connected_execution_neural_files(selected)
            connected_best_work = mini_connected_best_work_settings(brain)
        journal_receipt = journal.export_resume_state(directory / "diagnostic", binding_id=binding)
        from .basic_request_adaptation import FIELD as BASIC_REQUEST_ADAPTATION, checkpoint_record
        request_adapter = (checkpoint_record(brain)
            if getattr(cursor, "frontier_kind", None) != "native-chat-finalization-boundary" else None)
        if request_adapter is not None:
            continuation = {**continuation, BASIC_REQUEST_ADAPTATION: request_adapter}
        activity = {"context": {key: value for key, value in context.items() if key != "before_parameters"},
            "cursor": cursor, "continuation": continuation, **rng_owner, "activityClock": activity_clock}
        if connected_files is None:
            writer = ExecutionStateWriter(directory, policy=self.policy)
            payload = writer.encode(activity)
        else:
            from .mini_connected_cursor_paging import MiniConnectedCursorWriter
            writer = MiniConnectedCursorWriter(directory, brain, cancelled=cancelled)
            metadata_bytes = 65536 + 192 * sum(pager.status()["livePages"] for pager in writer.pagers)
            with self.policy.reserve_ram(metadata_bytes, "Connected Mini paused working-page inventory"):
                payload = writer.encode(activity)
                writer.require_captured_pages()
        frontier = {"checkpointId": identifier, "turnId": context["turn_id"], "inputSha256": context["input_sha256"],
            "lastStreamSequence": worker_state["lastStreamSequence"], "sampledTokens": int(cursor.generated.shape[1]) - cursor.input_length,
            "publishedTokens": cursor.emission_start - cursor.input_length,
            "phase": getattr(cursor, "frontier_kind", "native-text-token-boundary"), "exactSupportedResume": True}
        return {"format": self.format, "version": 2, "brainId": self.brain_id, "checkpointId": identifier,
            "status": "suspended", "bindingId": binding, "binding": binding_state, "phase": phase, "frontier": frontier,
            "minimumContextTokens": cursor.minimum_context_tokens(), "journal": journal_receipt, "files": writer.files,
            "payload": payload, "worker": worker_state, "backend": str(brain.device), "runtimeCompatibility": compatibility,
            **({"connectedMiniBestWork": connected_best_work} if connected_best_work is not None else {}),
            "presentation": {"input": context["clean"], "publishedText": worker_state["publishedText"],
                "actions": worker_state["actions"], "inputReceipt": context["admitted_input"]},
            "neuralFiles": connected_files if connected_files is not None else
                (_ordinary_neural_files(brain, binding_state) if "basicSource" in binding_state or "miniSource" in binding_state else
                {name: {"sha256": file_digest(brain.engine_path / name), "bytes": (brain.engine_path / name).stat().st_size}
                    for name in ("core.safetensors", "plasticity.safetensors")})}

    def stage_mini_connected_generation(self, brain, context, cursor, *, phase, worker_state, journal, continuation, selected, cancelled=None):
        """Write the immutable capsule for the mounted Root CAS, never a second active pointer."""
        from .execution_compatibility import capture_execution_compatibility
        from .execution_rng import capture_execution_rng
        from .mini_connected_execution_selection import require_mini_connected_cursor_type
        from .root_metadata_publication import _bound
        from .ultra_state_store import _Directory

        mount = getattr(brain, "_mini_connected_mount", None)
        if (mount is None or self.brain_id != brain.brain_id or self.engine != brain.engine_path
                or self.policy is not brain.resource_policy
                or context.get("before_parameters") is not journal or continuation.get("phase") != phase
                or worker_state.get("turnId") != context.get("turn_id")):
            raise ValueError("Connected Mini token staging needs its exact original live cursor and checkpoint Store")
        require_mini_connected_cursor_type(cursor, phase)
        mount.require_owner()
        clock = brain._owned_activity_clock()
        if not clock.paused:
            raise ValueError("Connected Mini token staging needs the original selected pause clock")
        identifier = uuid.uuid4().hex
        directory = self._root(create=True) / identifier
        directory.mkdir(mode=0o700)
        record = self._capture_generation(brain, context, cursor, phase, worker_state, journal, continuation,
            directory, identifier, clock.snapshot(), capture_execution_compatibility(brain.device),
            {"globalRng": capture_execution_rng(brain.device)}, selected=selected, cancelled=cancelled)
        with self.policy.reserve_ram(3 * _bound(record) + 262144, "Connected Mini selected token frontier metadata"):
            encoded = canonical(record)
            self.policy.require_disk(len(encoded) + 65536, "Connected Mini selected token frontier manifest")
            atomic_write_json(directory / ("m-" + hashlib.sha256(encoded).hexdigest() + ".json"), record)
        for path in (directory / "diagnostic", directory, self.root):
            with _Directory.root(path) as opened:
                opened.fsync()
        return record

    def _save_mini_visible(self, brain, context, cursor, phase, worker_state, journal, continuation):
        from .execution_compatibility import capture_execution_compatibility
        from .execution_rng import capture_execution_rng
        from .offload import NeuralStateResourcePause
        from .root_metadata_publication import _bound, observe_root_metadata_publication
        from .ultra_state_store import _Directory

        if (self.brain_id != brain.brain_id or self.engine != brain.engine_path or _MINI_VISIBLE_STAGE.get() is not None
                or context["before_parameters"] is not journal or continuation.get("phase") != phase
                or phase not in ("single-pass", "selected-replay")):
            raise ValueError("Mini pause needs the exact original admitted generation, journal and Store")
        clock = brain._owned_activity_clock()
        previously_paused = clock.paused
        self._root(create=True)
        identifier = uuid.uuid4().hex
        directory = self.root / identifier
        directory.mkdir(mode=0o700)
        record = None
        clock.pause()

        def stage(metadata):
            nonlocal record
            if record is not None:
                raise RuntimeError("Mini pause cannot stage the original frontier twice")
            record = self._capture_generation(brain, context, cursor, phase, worker_state, journal, continuation,
                directory, identifier, clock.snapshot(), capture_execution_compatibility(brain.device),
                {"globalRng": capture_execution_rng(brain.device)}, selected=metadata)
            if not _mini_visible_generation(record) or record["binding"]["mutable"] != metadata["mutable_state"]:
                raise ValueError("Mini token cursor must name its staged learned generation")
            policy = self.policy or brain.resource_policy
            with policy.reserve_ram(3 * _bound(record) + 262144, "Mini selected token frontier metadata"):
                encoded = canonical(record)
                policy.require_disk(len(encoded) + 65536, "Mini selected token frontier manifest")
                atomic_write_json(directory / ("m-" + hashlib.sha256(encoded).hexdigest() + ".json"), record)
            for path in (directory / "diagnostic", directory, self.root):
                with _Directory.root(path) as opened:
                    opened.fsync()
            return record

        def acknowledge(proof):
            if (proof.root is not brain or record is None or proof.metadata.get("native_execution") != record
                    or proof.metadata.get("mutable_state") != record["binding"]["mutable"]):
                raise ValueError("Mini pause and learned state were not selected by the same Root")
            _sync_ordinary_root(proof)

        with observe_root_metadata_publication(brain, acknowledge) as witness:
            token = _MINI_VISIBLE_STAGE.set((brain, stage))
            try:
                brain.save()
            finally:
                _MINI_VISIBLE_STAGE.reset(token)
                if witness.fate() in ("not-attempted", "old") and not previously_paused:
                    clock.resume()
            if witness.fate() != "selected" or not witness.acknowledged or record is None:
                raise RuntimeError("Mini suspension did not select an actual durable token Root")
        try:
            self._publish(directory, record)  # derived; selection already happened in brain.json
        except (OSError, NeuralStateResourcePause) as error:
            if getattr(error, "retirement_owner", None) is not None:
                raise
        return record

    def save(self, brain, context, cursor, *, phase, worker_state, journal, continuation):
        if getattr(brain.config, "hardware_tier", None) == "ultra-workstation":
            from .ultra_execution_checkpoint import save_ultra_execution
            return save_ultra_execution(self, brain, context, cursor, phase=phase,
                worker_state=worker_state, journal=journal, continuation=continuation)
        if context.get("turn_id") != worker_state.get("turnId"):
            raise ValueError("suspended chat context lost its owned turn")
        from .chat_finalization import NativeChatFinalizationCursor, require_finalization_checkpoint_source
        finalization = type(cursor) is NativeChatFinalizationCursor
        if finalization:
            require_finalization_checkpoint_source(cursor, brain, context, phase=phase,
                worker_state=worker_state, continuation=continuation)
            previous = ordinary_finalization_publication(brain)
            if previous is not None:
                if previous.store.engine != self.engine or previous.cursor is not cursor or previous.context is not context:
                    raise ValueError("another original ordinary capsule owns this request")
                return previous.finish(retry_root=True)
            publication = OrdinaryFinalizationPublication(self, brain, context, cursor, phase=phase,
                worker_state=worker_state, journal=journal, continuation=continuation)
            try: return publication.prepare()
            except BaseException as error:
                publication.error = error
                error.retirement_owner = publication.receipt or publication
                error.checkpoint_committed = publication.root_selected
                raise  # Unknown/new immutable evidence is never recursively deleted.
        from .generation_cursor import NativeGenerationCursor
        if getattr(brain, "_mini_native_host", None) is not None and type(cursor) is NativeGenerationCursor:
            return self._save_mini_visible(brain, context, cursor, phase, worker_state, journal, continuation)
        self._root(create=True)
        identifier = uuid.uuid4().hex
        directory = self.root / identifier
        directory.mkdir(mode=0o700)
        committed = False
        clock = brain._owned_activity_clock()
        previously_paused = clock.paused
        try:
            from .execution_rng import capture_execution_rng
            from .execution_compatibility import capture_execution_compatibility
            clock.pause()
            activity_clock = clock.snapshot()
            compatibility = capture_execution_compatibility(brain.device)
            from .basic_learning import basic_domain_for_brain
            basic = basic_domain_for_brain(brain) is not None
            global_rng = None if basic else capture_execution_rng(brain.device)
            # Caller owns a safe token boundary and all neural mutation locks.
            # Persist that exact brain before publishing a cursor bound to it.
            if basic:
                from .basic_sensory_learning import commit_basic_observed_phase
                if commit_basic_observed_phase(brain) is None:
                    brain.save()
                # Observations may have advanced the real committed source
                # during generation. Finalization must start at this boundary,
                # while the original pre-turn diagnostic baseline is retained.
                generation = brain.state_store._generation(brain.mutable_state_manifest)
                context["response_boundary_checksum"] = generation["metadata"]["parameterChecksum"]
            else:
                brain.save()
            if basic:
                from .basic_execution_state import basic_private_rng_marker
                rng_owner = {"privateRngOwner": basic_private_rng_marker(brain)}
            else:
                rng_owner = {"globalRng": global_rng}
            result = self._capture_generation(brain, context, cursor, phase, worker_state, journal, continuation,
                directory, identifier, activity_clock, compatibility, rng_owner)
            self._publish(directory, result)
            committed = True
            return result
        finally:
            if not committed:
                # This exact directory was generated above; no imported or
                # caller-supplied path is a recursive cleanup target.
                shutil.rmtree(directory, ignore_errors=True)
                if not previously_paused:
                    clock.resume()

    def restore(self, brain, expected_id, *, _ultra_inherited_binding=None, _standard_inherited_source=None,
                _prepare_connected_mini_resume=None, _prepare_solo_mini_resume_append=None):
        value = self.current(expected_id)
        if _ultra_inherited_binding is None:
            expected_binding = binding_for(brain, value["frontier"]["turnId"])
        else:
            from .ultra_inherited_binding import UltraInheritedCursorBinding
            if type(_ultra_inherited_binding) is not UltraInheritedCursorBinding:
                raise ValueError("inherited native restore requires its exact full-state comparison capability")
            expected_binding = _ultra_inherited_binding.require_restore(self, brain, value)
        if value["status"] != "suspended" or value["bindingId"] != expected_binding:
            raise ValueError("native continuation no longer matches its committed neural state")
        if value.get("basicIdentityAssociation") is not None:
            from .basic_origin import basic_birth_metadata
            from .basic_execution_state import validate_basic_cursor_identity
            # The ordinary typed cursor/reader remains the only restorer.
            # Check copied association DATA against the SAME actual private
            # domain's verified birth receipt, not a caller's saved flag.
            validate_basic_cursor_identity(value, basic_birth_metadata(brain))
        if value["backend"] != str(brain.device):
            raise ValueError("exact native continuation requires its recorded compute backend")
        self.require_supported_frontier(value)
        if _mini_visible_generation(value):
            # Before live state can advance, restore an omitted derived
            # pointer from the exact (already verified) authoritative Root.
            selected = self._read(self.engine / "brain.json").get("native_execution")
            pointer = self.root / "active.json"
            expected = {"brainId": self.brain_id, "checkpointId": expected_id,
                "manifestSha256": hashlib.sha256(canonical(value)).hexdigest()}
            if (selected is not None and same_execution_source(selected, value)
                    and (not pointer.exists() or self._read(pointer) != expected)):
                self._publish(self.root / expected_id, value)
        if _standard_inherited_source is not None:
            from .connected_execution_owner import StandardInheritedSourceBinding
            if type(_standard_inherited_source) is not StandardInheritedSourceBinding or _ultra_inherited_binding is not None:
                raise ValueError("inherited Standard restoration needs its distinct actual source binding")
            _standard_inherited_source.require_restore(self, brain, value)
        directory = self.root / expected_id
        reader = journal = source_scope = source_permit = receipt = standard_ack = None
        try:
            if value["frontier"]["phase"] == "native-chat-finalization-boundary":
                from .chat_finalization_sources import prepare_restore_source
                source_permit = _FinalizationRestoreSourcePermit(_FINALIZATION_SOURCE_KEY, self, brain, value)
                source_scope = prepare_restore_source(source_permit)
            options = {} if source_scope is None else {"_finalization_source": source_scope}
            if "connectedMiniSourceSha256" in value.get("binding", {}):
                from .mini_connected_cursor_paging import MiniConnectedCursorReader
                if options or _ultra_inherited_binding is not None or _standard_inherited_source is not None:
                    raise ValueError("Connected Mini cursor cannot borrow a different restore authority")
                if (_prepare_connected_mini_resume is not None and value["phase"] == "single-pass"
                        and value["frontier"]["phase"] == "native-text-token-boundary"):
                    # Existing CPU qualification or a warm device decision
                    # needs the exact quiescent source before page restoration.
                    # This caller-owned optimization cannot replace the reader,
                    # saved manifest, cache or the original continuation below.
                    _prepare_connected_mini_resume(value)
                reader = MiniConnectedCursorReader(directory, value["files"], brain)
            elif value.get("version") == 3 and torch.device(brain.device).type != "cpu":
                from .ultra_execution_tensor_reader import UltraExecutionStateReader
                reader = UltraExecutionStateReader(directory, value["files"], brain=brain,
                    pager=brain.working_attention_pager, device=brain.device, policy=self.policy, **options)
            else:
                if (_prepare_solo_mini_resume_append is not None and not options
                        and _ultra_inherited_binding is None and _standard_inherited_source is None
                        and _mini_visible_generation(value) and value["phase"] == "single-pass"):
                    _prepare_solo_mini_resume_append(value)
                reader = ExecutionStateReader(directory, value["files"], pager=brain.working_attention_pager,
                    device=brain.device, policy=self.policy, **options)
            if source_scope is not None: source_scope.attach_reader(reader)
            payload = reader.decode(value["payload"])
            if source_scope is not None: source_scope.bind_payload(reader, payload)
            cursor, context = payload["cursor"], payload["context"]
            from .chat_finalization import NativeChatFinalizationCursor, require_finalization_payload
            finalization = type(cursor) is NativeChatFinalizationCursor
            if getattr(cursor, "frontier_kind", "native-text-token-boundary") != value["frontier"]["phase"]:
                raise ValueError("native continuation payload has a different execution frontier kind")
            if payload.get("activityClock") != brain._owned_activity_clock().snapshot() or not brain.activity_clock.paused:
                raise ValueError("exact continuation requires its sealed paused activity clock")
            if (context.get("turn_id") != value["frontier"]["turnId"] or context.get("input_sha256") != value["frontier"]["inputSha256"]
                    or context.get("clean") != value["presentation"]["input"]
                    or int(cursor.generated.shape[1]) - cursor.input_length != value["frontier"]["sampledTokens"]
                    or cursor.emission_start - cursor.input_length != value["frontier"]["publishedTokens"]
                    or not finalization and brain.tokenizer.decode(cursor.generated[0, cursor.input_length:cursor.emission_start].detach().cpu().tolist())
                        != value["presentation"]["publishedText"]):
                raise ValueError("native continuation activity differs from its published frontier")
            if finalization:
                require_finalization_payload(cursor, context, value, payload["continuation"])
            from .parameter_diagnostics import ParameterDeltaJournal
            roots = [(name, getattr(brain, name)) for name in ParameterDeltaJournal.scope["modules"]]
            from .chat_finalization import decoded_finalization_sources
            guard = (source_scope.decoded_guard() if source_scope is not None else
                decoded_finalization_sources(cursor, context, payload["continuation"]) if finalization else nullcontext())
            with guard:
                journal = ParameterDeltaJournal.from_resume_state(roots, directory / "diagnostic", binding_id=value["bindingId"],
                    expected_manifest_sha256=value["journal"]["manifestSha256"],
                    directory=brain._live_paging_cache_directory / "core-diagnostics",
                    reserve_ram=brain._reserve_core_diagnostic_state, reserve_disk=brain.resource_policy.require_disk,
                    resource_policy=brain.resource_policy,
                    **({"_ultra_inherited_binding": _ultra_inherited_binding} if _ultra_inherited_binding is not None else {}))
            payload["context"]["before_parameters"] = journal
            if finalization:
                from .chat_finalization import bind_verified_finalization_cursor
                context["generation_started_at"] = time.perf_counter() - payload["continuation"]["generationElapsedSeconds"]
                receipt = _VerifiedFinalizationRestore(_FINALIZATION_RESTORE_KEY, self, brain, value, payload, reader,
                    source_scope=source_scope, journal=journal, runtime_started_at=context["generation_started_at"])
                if source_scope is not None: source_scope.stage_binding(receipt)
                receipt.previous_metadata = {name: (hasattr(brain.decoder, name), getattr(brain.decoder, name, None))
                    for name in cursor.metadata}
                try: bind_verified_finalization_cursor(self, brain, value, payload, _receipt=receipt)
                finally: receipt.active = False
                if source_scope is not None:
                    source_scope.source_reader.rebind_after_restore(cursor, receipt)
                    source_scope.adopt_live(cursor, receipt)
            from .basic_request_adaptation import FIELD as BASIC_REQUEST_ADAPTATION, restore
            from .basic_sensory_learning import basic_chat_read_scope
            request_adapter = payload["continuation"].get(BASIC_REQUEST_ADAPTATION)
            basic_token_resume = False
            if not finalization and ("basicSource" in value["binding"] or request_adapter is not None):
                from .basic_learning import basic_domain_for_brain
                basic_token_resume = basic_domain_for_brain(brain) is not None
            if request_adapter is not None and not basic_token_resume:
                raise ValueError("Basic request adaptation is only valid at a Basic token continuation")
            with (_standard_inherited_source.restore_routes(self, brain, value)
                    if _standard_inherited_source is not None else nullcontext()), (
                    basic_chat_read_scope(brain) if basic_token_resume else nullcontext()):
                if request_adapter is not None:
                    restore(brain, request_adapter, context["clean"], context["prompt_ids"], context["admitted_input"])
                payload["cursor"].bind_verified_cache(brain.decoder)
            if finalization: receipt.transfer_cursor_lifetime()
            if source_permit is not None: source_permit.transferred = True
            if _standard_inherited_source is not None:
                standard_ack = _StandardInheritedRestoreAcknowledgement(_STANDARD_RESTORE_KEY,
                    _standard_inherited_source, self, brain, value, payload, reader, journal)
                _standard_inherited_source.acknowledge_restore(standard_ack)
            return value, payload, reader
        except BaseException as operation:
            if receipt is not None and receipt.previous_metadata is not None:
                for name, (present, previous) in receipt.previous_metadata.items():
                    if present: setattr(brain.decoder, name, previous)
                    elif hasattr(brain.decoder, name): delattr(brain.decoder, name)
            if source_scope is None and source_permit is not None: source_scope = source_permit.scope
            try:
                if reader is not None: reader.close()
                if source_scope is not None: source_scope.close()
                if journal is not None: journal.close()
            except BaseException as cleanup:
                if source_permit is not None: source_permit.retained = True
                if source_scope is not None: cleanup.retirement_owner = source_scope
                cleanup.operation_error = operation
                raise cleanup from operation
            raise
        finally:
            if standard_ack is not None: standard_ack.active = False
            if source_permit is not None:
                source_permit.active = False
                if self.__dict__.get("_finalization_source_permit") is source_permit:
                    self.__dict__.pop("_finalization_source_permit")

    def require_supported_frontier(self, value=None):
        """Qualify execution, distinct from archival reading of old state.

        Complete old exports and explicit Stop remain readable. They may not
        be advertised/adopted as executable without a real saved runtime and
        paused clock, and are never retroactively assigned those seals.
        """
        value = self.current() if value is None else value
        if (not isinstance(value, dict) or value.get("status") != "suspended" or value.get("brainId") != self.brain_id
                or value.get("format") != self.format or value.get("version") not in (2, 3)):
            raise ValueError("only an actual suspended frontier can be qualified for execution")
        if value.get("version") == 3:
            from .ultra_execution_checkpoint import require_ultra_static_compatibility
            require_ultra_static_compatibility(value)
        else:
            from .execution_compatibility import require_execution_compatibility
            require_execution_compatibility(value.get("runtimeCompatibility"), value["backend"])
        binding = value.get("binding")
        if type(binding) is dict and "connectedMiniSourceSha256" in binding:
            from .mini_connected_execution_selection import mini_connected_execution_runtime_sha256
            from .mini_connected_best_work import require_mini_connected_best_work
            # A satisfying manifest supplied by a caller is not authority:
            # `current` re-authenticates the actually selected Root + file.
            if (self.current(value["checkpointId"]) != value
                    or binding.get("connectedMiniRuntimeSha256") != mini_connected_execution_runtime_sha256()):
                raise ValueError("Connected Mini continuation changed its selected Root or exact runtime")
            require_mini_connected_best_work(value.get("connectedMiniBestWork"))
            return value
        payload = value.get("payload")
        if not isinstance(payload, dict) or payload.get("kind") != "map" or not isinstance(payload.get("entries"), list):
            raise ValueError("exact continuation has no closed activity payload")
        members = [row[1] for row in payload["entries"] if isinstance(row, list) and len(row) == 2 and row[0] == "activityClock"]
        if len(members) != 1 or not isinstance(members[0], dict) or members[0].get("kind") != "map":
            raise ValueError("this saved frontier has no sealed paused activity clock; exact restore is unsupported")
        entries = members[0].get("entries")
        if not isinstance(entries, list) or len(entries) != 4 or any(not isinstance(row, list) or len(row) != 2 or type(row[0]) is not str for row in entries):
            raise ValueError("saved paused activity clock structure is invalid")
        clock = dict(entries)
        from .activity_clock import ActivityClock
        parsed = ActivityClock.from_state(clock)
        if not parsed.paused:
            raise ValueError("saved execution activity clock must be paused")
        metadata = self._read(self.engine / "brain.json")
        binding = value.get("binding")
        if "mini_application_checkpoint" in metadata or isinstance(binding, dict) and "miniSource" in binding:
            from .mini_application_checkpoint import mini_execution_runtime_sha256, require_saved_mini_execution_source
            require_saved_mini_execution_source(metadata, binding)
            if binding.get("miniRuntimeSha256") != mini_execution_runtime_sha256():
                raise ValueError("Mini continuation runtime changed from its recorded LittleBit sources")
            if (binding.get("turnId") != value["frontier"]["turnId"]
                    or hashlib.sha256(canonical(binding)).hexdigest() != value["bindingId"]):
                raise ValueError("Mini continuation lost its exact suspended binding")
        if value["version"] == 2 and value["frontier"]["phase"] == "native-chat-finalization-boundary":
            selected = metadata.get("native_execution")
            if (type(selected) is not dict or selected.get("status") != "suspended" or not same_execution_source(selected, value)):
                raise ValueError("finished continuation has no authoritative ordinary Root selection")
        if metadata.get("brain_id") != self.brain_id or metadata.get("activity_clock") != clock:
            raise ValueError("saved execution activity clock differs from its exact learned-state owner")
        return value

    def update_worker(self, expected_id, worker_state):
        value = self.current(expected_id)
        if value.get("binding", {}).get("connectedMiniSourceSha256") is not None:
            raise ValueError("Connected Mini cursor updates must be selected by its original Root")
        if value["status"] != "suspended" or worker_state.get("turnId") != value["frontier"]["turnId"]:
            raise ValueError("observation update does not own a suspended turn")
        value = {**value, "worker": worker_state}
        return self._publish(self.root / expected_id, value)

    def finish(self, expected_id, *, turn_id, stopped=False):
        value = self.current(expected_id)
        if value.get("binding", {}).get("connectedMiniSourceSha256") is not None:
            raise ValueError("Connected Mini cursor completion must be selected by its original Root")
        if value["frontier"]["turnId"] != turn_id:
            raise ValueError("native completion does not own this suspended turn")
        if value["status"] != "suspended":
            if value["status"] == ("stopped" if stopped else "completed"):
                if value.get("version") == 2 and value["frontier"]["phase"] == "native-chat-finalization-boundary":
                    return self._publish(self.root / expected_id, value)  # Repair derived status; never revive the old suspended pointer.
                return value
            raise ValueError("native continuation was already terminated differently")
        value = {**value, "status": "stopped" if stopped else "completed"}
        return self._publish(self.root / expected_id, value)

    def mark_unloaded(self):
        self._root(create=True)
        atomic_write_json(self.root / "unloaded.json", {"brainId": self.brain_id, "explicitLoadRequired": True})

    def explicitly_unloaded(self):
        self._root()
        path = self.root / "unloaded.json"
        if not path.exists():
            return False
        value = self._read(path)
        if value != {"brainId": self.brain_id, "explicitLoadRequired": True}:
            raise ValueError("invalid unloaded instance ownership marker")
        return True

    def mark_loaded(self):
        if self.explicitly_unloaded():
            (self.root / "unloaded.json").unlink()
