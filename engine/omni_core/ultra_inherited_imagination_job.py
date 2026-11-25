"""Actual inherited native media job and immutable, idempotent file delivery.

The stdio/control lane may authorize/flag an issued job. Only its original
neural thread, AFTER a fresh real cursor checkpoint, can execute it. This
module never creates a brain/model, shadows parameters or submits a decoder
to a ThreadPool. Failed/uncertain production is retained, never regenerated.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import base64
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import uuid
import weakref

from .ultra_inherited_imagination_files import ARTIFACT_FORMAT, canonical, digest, validate_artifact


_KEY = object()
_JOBS, _DELIVERIES, _RETIRED = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()
_JOB_OPERANDS = weakref.WeakKeyDictionary()
_REBINDS = weakref.WeakSet()
_DELIVERY_SOURCES, _DELIVERY_TARGETS, _DELIVERY_RETIREMENTS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_DEFERRED_DELIVERY_PENDING, _DEFERRED_CONTINUATION_ACKS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_EFFECTS, _STORAGE_REGISTRATIONS = weakref.WeakSet(), weakref.WeakSet()
_PAYLOAD_WRITERS, _STORAGE_DATA_WRITERS = weakref.WeakSet(), weakref.WeakSet()
_STORAGE_KEY = object()
_STORAGE_DISCARD_KEY, _STORAGE_DISCARDS = object(), weakref.WeakSet()
_PRODUCER_EXITS, _DISCARD_TARGETS = weakref.WeakSet(), weakref.WeakSet()


def _identity(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _file_hash(handle):
    handle.seek(0); value = hashlib.sha256()
    for chunk in iter(lambda: handle.read(65536), b""): value.update(chunk)
    handle.seek(0)
    return value.hexdigest()


def _canonical_chunks(value):
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    for part in encoder.iterencode(value):
        for offset in range(0, len(part), 4096):
            yield part[offset:offset + 4096].encode("utf-8")


def _authorization_context(job):
    """Only the two actual owners of the ORIGINAL emitted operands."""
    if type(job) is UltraInheritedImaginationJob and job in _JOBS:
        job.require_control()
        operands = _JOB_OPERANDS.get(job)
        if operands is None: raise RuntimeError("native authorization precedes its actual selected operands")
        return operands, job.session.root_turn_id
    from .ultra_inherited_imagination_deferred import require_deferred_authorization_context
    return require_deferred_authorization_context(job)


class _SourceRebound:
    """Exact source-retirement handoff; cleanup-only after real cursor rebind."""
    def __init__(self, key, job, session):
        if key is not _KEY: raise TypeError("media source settlement requires its actual cursor handoff")
        self.job, self.session = job, session
        _REBINDS.add(self)


def acknowledge_source_rebound(job, session):
    from .ultra_connected_execution import UltraInheritedExecutionSession
    job = require_inherited_imagination_job(job)
    if job.source_rebound is not None:
        if job.source_rebound not in _REBINDS or job.source_rebound.session is not session:
            raise ValueError("native media source retirement changed its actual handoff owner")
        return
    if (type(session) is not UltraInheritedExecutionSession or job.session is not session or job.delivery is None
            or job.phase != "artifact-committed" or not job.snapshot.closed
            or session.source_snapshot is None or session.source_snapshot is job.snapshot
            or session.source_snapshot.closed or session.source_snapshot.state != "retained"):
        raise ValueError("native media source retirement precedes its genuine new CURRENT cursor/source")
    job.source_rebound = _SourceRebound(_KEY, job, session)


class _Authorization:
    """Actual Main ToolIntentJournal inode/raw bytes, not a permission dict."""
    def __init__(self, job, params):
        self.job, self.file, self.lease, self.before, self.path = job, None, None, None, None
        self.claim_file = self.claim_lease = self.claim_before = self.claim_path = None
        self.execution_id = params["executionId"]
        self.request_identity = None
        self.value = None
        self.closed = False
        self.verified = False

    def open(self, params):
        from .ultra_state_store import _safe_ancestors
        import re
        job = self.job; job.require_control()
        if (type(self.execution_id) is not str or re.fullmatch(r"[a-f0-9-]{36}", self.execution_id, re.I) is None
                or type(params.get("argumentsJson")) is not str):
            raise ValueError("native imagination authorization has another actual Main execution identity")
        path = job.root.engine_path / "operational-tool-intents" / (self.execution_id + ".json")
        if Path(str(params.get("intentPath", ""))).absolute() != path.absolute():
            raise ValueError("native imagination authorization is not its actual owned Main intent")
        identity = (self.execution_id, params.get("requestId"), params.get("argumentSha256"),
            len(params["argumentsJson"]), hashlib.sha256(params["argumentsJson"].encode()).hexdigest(), str(path))
        if self.request_identity is None: self.request_identity = identity
        elif self.request_identity != identity:
            raise ValueError("native imagination authorization retry changed its original Main request/bytes")
        if self.path is None: self.path = path
        elif self.path != path: raise ValueError("native imagination authorization changed its original owned path")
        if self.file is None:
            _safe_ancestors(self.path.parent)
            before = self.path.lstat()
            if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
                raise ValueError("native imagination authorization cannot follow a file link")
            self.before = _identity(before)
            self.file = os.fdopen(os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.require()
        if self.lease is None:
            self.lease = job.root.resource_policy.reserve_ram(self.before[2] * 24 + 65536,
                "native inherited imagination actual Main authorization receipt")
        self.require()
        if self.value is None:
            self.file.seek(0)
            raw = self.file.read(self.before[2] + 1)
            if len(raw) != self.before[2]: raise ValueError("native imagination authorization changed its exact extent")
            value = json.loads(raw)
            self.require()
            self.value, self.raw_sha = value, hashlib.sha256(raw).hexdigest()
        value = self.value
        args_raw = params["argumentsJson"]
        args = json.loads(args_raw)
        operands, root_turn_id = _authorization_context(job)
        expected = copy.deepcopy(operands[2])
        expected.update(neuralActionId=job.root_action_id, chatTurnId=root_turn_id)
        from .ultra_inherited_imagination_receipt import _same_json
        if (type(args) is not dict or not _same_json(args, expected) or hashlib.sha256(args_raw.encode()).hexdigest() != params.get("argumentSha256")
                or value.get("format") != "omni-authorized-tool-intent" or value.get("formatVersion") != 1
                or value.get("state") != "authorized-before-side-effects" or value.get("id") != self.execution_id
                or value.get("brainId") != job.root.brain_id or value.get("requestId") != params.get("requestId")
                or value.get("toolId") != "modality.imagine" or value.get("action") != "generate"
                or value.get("argumentSha256") != params.get("argumentSha256") or value.get("chatTurnId") != root_turn_id
                or value.get("neuralActionId") != job.root_action_id or value.get("permission") not in ("ask", "auto", "full")):
            raise ValueError("native imagination authorization differs from its original selected action/Main journal")
        binding = value.get("nativeEffect")
        if (type(binding) is not dict or set(binding) != {"format", "version", "brainId", "chatTurnId", "nativeActionId", "actionEventId", "invocationSha256"}
                or binding.get("format") != "omni-main-native-tool-intent" or binding.get("version") != 1
                or binding.get("brainId") != job.root.brain_id or binding.get("chatTurnId") != root_turn_id
                or binding.get("nativeActionId") != job.root_action_id
                or type(binding.get("actionEventId")) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", binding["actionEventId"]) is None
                or type(binding.get("invocationSha256")) is not str or re.fullmatch(r"[a-f0-9]{64}", binding["invocationSha256"]) is None):
            raise ValueError("native imagination authorization lacks its actual original native effect binding")
        from .ultra_inherited_imagination_files import native_tool_claim_id
        claim_id = native_tool_claim_id(job.root.brain_id, root_turn_id, job.root_action_id)
        claim_path = self.path.parent / (claim_id + ".json")
        if self.claim_path is None: self.claim_path = claim_path
        elif self.claim_path != claim_path: raise ValueError("native imagination changed its original stable claim path")
        if self.claim_file is None:
            claim_before = self.claim_path.lstat()
            if not stat.S_ISREG(claim_before.st_mode) or stat.S_ISLNK(claim_before.st_mode):
                raise ValueError("native imagination claim cannot follow a file link")
            self.claim_before = _identity(claim_before)
            self.claim_file = os.fdopen(os.open(self.claim_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.require()
        if self.claim_lease is None:
            self.claim_lease = job.root.resource_policy.reserve_ram(self.claim_before[2] * 24 + 65536,
                "native inherited imagination original stable Main claim")
        self.require()
        self.claim_file.seek(0)
        claim_raw = self.claim_file.read(self.claim_before[2] + 1)
        if len(claim_raw) != self.claim_before[2]:
            raise ValueError("native imagination claim changed its exact extent")
        claim = json.loads(claim_raw)
        expected_claim = {**value, "id": claim_id, "nativeClaim": {
            "format": "omni-main-native-tool-intent-claim", "version": 1,
            "executionId": self.execution_id, "intentSha256": self.raw_sha}}
        if not _same_json(claim, expected_claim):
            raise ValueError("native imagination has no exact original pre-effect stable Main claim")
        self.verified = True
        self.require()

    def require(self):
        self.job.require_control()
        if (self.closed or self.file is None or self.file.closed or self.before != _identity(os.fstat(self.file.fileno()))
                or self.before != _identity(self.path.lstat()) or self.path.is_symlink()):
            raise ValueError("native imagination lost its actual original Main intent inode")
        if self.claim_file is not None and (self.claim_file.closed
                or self.claim_before != _identity(os.fstat(self.claim_file.fileno()))
                or self.claim_before != _identity(self.claim_path.lstat()) or self.claim_path.is_symlink()):
            raise ValueError("native imagination lost its actual original stable Main claim inode")

    def close(self):
        if self.closed: return
        if self.file is not None: self.file.close(); self.file = None
        if self.claim_file is not None: self.claim_file.close(); self.claim_file = None
        self.value = None  # Drop parsed original metadata before its actual RAM lease.
        if self.lease is not None: self.lease.release(); self.lease = None
        if self.claim_lease is not None: self.claim_lease.release(); self.claim_lease = None
        self.closed = True


class _NativePayloadFile:
    """Actual inherited output sink; ordinary payload writes are unchanged."""
    def __init__(self, key, effects, path, size):
        if key is not _STORAGE_KEY or effects not in _EFFECTS: raise TypeError("native payload needs its original effects issuer")
        self.effects, self.policy, self.path, self.promised = effects, effects.root.resource_policy, Path(path), size
        self.handle = self.lease = self.identity = self._inherited_storage = None
        self.closed, self.byte_count, self.sha256 = False, 0, None
        _PAYLOAD_WRITERS.add(self)
        registration = effects.register_storage(self, size, "artifact")
        self.lease = registration.admit_spill("artifact", size + 65536, "native inherited original artifact allocation")
        registration.bind_reservation(self.lease, self.path)
        self.handle = registration.open_backing()
        self.identity = registration.file_identity
        self.lease.commit(path=self.path, promised_bytes=size, retain_open_backing=True)

    def write_payload(self, payload):
        from .media_streaming_codec import EncodedMediaFile
        self.effects.require_storage_context()
        if self.closed or self.byte_count or self.sha256 is not None: raise RuntimeError("native output sink cannot replay a payload write")
        if type(payload) is bytes:
            expected = hashlib.sha256(payload).hexdigest()
            chunks = (memoryview(payload)[offset:offset + 65536] for offset in range(0, len(payload), 65536))
        elif type(payload) is EncodedMediaFile:
            source = require_native_media_storage_registration(payload._inherited_storage)
            if source.effects is not self.effects or not payload.complete or payload.byte_count != self.promised:
                raise ValueError("native payload changed its actual sealed same-operation encoder")
            payload.verify(); payload.handle.seek(0); expected = payload.sha256
            chunks = iter(lambda: payload.handle.read(65536), b"")
        else: raise TypeError("native payload is not its actual immutable bytes/owned encoder")
        checksum = hashlib.sha256()
        for block in chunks:
            if self.effects.job.cancelled(): raise InterruptedError("native artifact copy stopped; original partial bytes remain owned")
            self.policy.require_disk(len(block) + 4096, "native bounded artifact output write")
            self._inherited_storage.require_write(self)
            view = memoryview(block)
            while view:
                written = self.handle.write(view)
                if not written: raise OSError("native artifact output made no progress")
                checksum.update(view[:written]); self.byte_count += written; view = view[written:]
        if self.byte_count != self.promised or checksum.hexdigest() != expected:
            raise ValueError("native output changed its original exact payload extent/hash")
        self.handle.flush(); os.fsync(self.handle.fileno()); self.sha256 = expected
        self.lease.commit(path=self.path, promised_bytes=self.promised, retain_open_backing=True)
        return self.path


def is_inherited_media_payload_writer(value):
    return type(value) is _NativePayloadFile and value in _PAYLOAD_WRITERS


def write_inherited_media_payload(value, payload):
    if not is_inherited_media_payload_writer(value): raise TypeError("native payload has no original issued output sink")
    return value.write_payload(payload)


class _NativeStorageDataFile:
    """The original operation's descriptor file, not a second journal/grant."""
    def __init__(self, key, effects, path):
        if key is not _STORAGE_KEY or effects not in _EFFECTS:
            raise TypeError("native storage DATA needs its actual original effects owner")
        self.effects, self.policy, self.path = effects, effects.root.resource_policy, Path(path)
        self.promised = 0
        self.handle = self.lease = self._inherited_storage = None
        self.registration = None
        self.closed = False
        self.append_leases = []
        _STORAGE_DATA_WRITERS.add(self)

    def open(self):
        registration = self._inherited_storage
        if registration is None: registration = self.effects.register_storage(self, 0, "descriptor")
        self.registration = require_native_media_storage_registration(registration)
        if self.lease is None:
            self.lease = registration.admit_spill("descriptor", 65536, "native original pending storage DATA descriptor")
        registration.bind_reservation(self.lease, self.path)
        self.handle = registration.open_backing()
        self.lease.commit(path=self.path, promised_bytes=0, retain_open_backing=True)
        return self


class NativeMediaStorageRegistration:
    """Original live allocation custody; ledger protection is DATA-only.

    The issuer is the actual inherited producer scope, not a serialized path,
    purpose, PID or pending descriptor. Stop/failure never authorizes delete.
    """
    def __init__(self, key, effects, owner, expected_bytes, role):
        if key is not _STORAGE_KEY or effects not in _EFFECTS:
            raise TypeError("native media storage needs its actual original effects issuer")
        effects.require_storage_context()
        self.effects, self.owner, self.policy = effects, owner, effects.root.resource_policy
        self.expected_bytes, self.role, self.ordinal = expected_bytes, role, len(effects.storage)
        self.thread, self.phase = threading.get_ident(), "preparing"
        self.lease = self.path = self.handle = self.file_identity = self.directory_identity = None
        self.raw_descriptor = None
        self.metadata_lease = self.completion = self.discard = None
        self.metadata_extra, self.metadata_bytes = [], 32768
        self.metadata_admissions = {}
        self.spill_admissions = {}
        self._lease_origin = self._file_origin = None
        self._rename_origin = None
        self.removed_files = self.removed_bytes = 0
        self._removal = None
        self.identity = effects.storage_identity()
        self._origin = effects, owner, self.policy, self.expected_bytes, role, self.ordinal, self.identity
        _STORAGE_REGISTRATIONS.add(self)

    def require_custody(self):
        if (type(self) is not NativeMediaStorageRegistration or self not in _STORAGE_REGISTRATIONS
                or self._origin != (self.effects, self.owner, self.policy, self.expected_bytes, self.role, self.ordinal, self.identity)
                or threading.get_ident() != self.thread or self.effects not in _EFFECTS
                or not any(value is self for value in self.effects.storage)):
            raise ValueError("native storage lost its actual original allocation custody")
        if self.lease is not None and self._lease_origin is not None and (self.lease is not self._lease_origin[0] or self.path != self._lease_origin[1]):
            raise ValueError("native storage changed its actual original lease/path binding")
        if self.handle is not None and self._file_origin is not None and (self.handle is not self._file_origin[0] or self.file_identity != self._file_origin[1]):
            raise ValueError("native storage changed its actual original FD binding")
        return self

    def prepare(self):
        self.require_custody(); self.effects.require_storage_context()
        if self.metadata_lease is None:
            self.metadata_lease = self._admit_metadata("descriptor", 32768, "original inherited media storage descriptor custody")
        self.effects.require_storage_context()
        if self.role != "descriptor": self.effects.record_storage_data(self, "planned")
        self.phase = "prepared"

    def _admit_metadata(self, key, byte_count, purpose):
        """Same canonical pre-return grant custody, never a second promise."""
        from .offload import ResourcePolicy
        from .shared_resource_ledger import SharedResourceLedger
        self.require_custody()
        if type(self.policy) is not ResourcePolicy: raise TypeError("native storage metadata needs its actual RCC")
        record = self.metadata_admissions.get(key)
        if record is not None:
            if (record["bytes"], record["purpose"]) != (byte_count, purpose):
                raise ValueError("native storage metadata changed its original admission")
            self._resolve_metadata_admission(record)
            if record["pending"]: raise RuntimeError("original native storage RAM admission remains uncertain; retain without a second reserve") from record["error"]
            if record["lower"] is not None: return record["lower"]
        record = {"bytes": byte_count, "purpose": purpose, "ledger": self.policy.shared_ledger,
            "reserve": ResourcePolicy.reserve_ram, "lower_reserve": SharedResourceLedger.reserve,
            "pending": True, "lower": None, "error": None}
        self.metadata_admissions[key] = record  # BEFORE canonical admission/return callbacks.
        try:
            value = self.policy.reserve_ram(byte_count, purpose)
            lower = self._metadata_lower(value, record)
            if lower is None: raise ValueError("native storage metadata returned another lower admission")
            record["lower"], record["pending"] = lower, False
            return value
        except BaseException as error:
            record["error"] = error
            self._resolve_metadata_admission(record)
            raise

    def _metadata_lower(self, value, record):
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        if type(value) is _PolicyResourceLease: value = value._lease
        return value if type(value) is SharedAllocationLease and value.kind == "ram" and value.ledger is record["ledger"] else None

    def _resolve_metadata_admission(self, record):
        from .offload import NeuralStateResourcePause
        from .shared_resource_ledger import SharedQuotaPause
        if not record["pending"]: return
        error = record["error"]
        trace = None if error is None else error.__traceback__
        cause = None if error is None else error.__cause__
        policy_seen, cause_checked = False, False
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is getattr(record["reserve"], "__code__", None) and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("estimated_bytes") == record["bytes"] and frame.f_locals.get("operation") == record["purpose"]):
                policy_seen = True
                lower = self._metadata_lower(frame.f_locals.get("lease"), record)
                if lower is not None:
                    record["lower"], record["pending"], record["error"] = lower, False, None
                    return
                status = frame.f_locals.get("status")
                if (type(error) is NeuralStateResourcePause and "lease" not in frame.f_locals
                        and type(status) is dict and error.status == status and status.get("memoryPressure") is True):
                    record["pending"], record["error"] = False, None
                    return
            # Canonical SharedQuotaPause is raised before INSERT in this exact
            # lower method; its transaction has rolled back before the outer
            # RCC handler returns. An unknown commit/OOM never enters here.
            if (policy_seen and type(cause) is SharedQuotaPause and frame.f_code is getattr(record["lower_reserve"], "__code__", None)
                    and frame.f_locals.get("self") is record["ledger"] and frame.f_locals.get("owner") == self.identity[0]
                    and frame.f_locals.get("kind") == "ram" and frame.f_locals.get("byte_count") == record["bytes"]
                    and frame.f_locals.get("status") == cause.status):
                record["pending"], record["error"] = False, None
                return
            trace = trace.tb_next
            if trace is None and not cause_checked:
                cause_checked = True
                if policy_seen and type(cause) is SharedQuotaPause: trace = cause.__traceback__

    def _retire_metadata(self):
        for record in self.metadata_admissions.values():
            self._resolve_metadata_admission(record)
            if record["pending"]: raise RuntimeError("native storage cleanup retains its original unresolved RAM admission") from record["error"]
            if record["lower"] is not None:
                record["lower"].release()
                record["lower"] = None  # Only AFTER actual same-grant release RETURN ACK.
        self.metadata_admissions.clear()
        self.metadata_lease = None
        self.metadata_extra.clear()

    def admit_spill(self, key, byte_count, purpose, terminal=None):
        from .ultra_inherited_imagination_files import _PendingMediaSpillAdmission, _SPILL_ADMISSION_KEY
        self.require_custody()
        if terminal is None: self.effects.require_storage_context()
        else: require_native_media_storage_terminal(self, terminal)
        admission = self.spill_admissions.get(key)
        if admission is None:
            admission = _PendingMediaSpillAdmission(_SPILL_ADMISSION_KEY, self, self.policy, byte_count, purpose)
            self.spill_admissions[key] = admission  # BEFORE the first actual lower grant.
        elif (admission.byte_count, admission.purpose) != (byte_count, purpose):
            raise ValueError("native spill retry changed its original pending allocation")
        return admission.acquire()

    def _require_current_write_grant(self):
        from .drive_pool import PlacedSpillLease
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        self.require_custody()
        if self.lease is None: return  # The genuine allocator has not issued a backing yet.
        if type(self.lease) is PlacedSpillLease:
            manager = None if self.policy.device_resources is None else self.policy.device_resources._drive_pool
            if self.lease.manager is not manager or not self.lease.owns_path(self.path):
                raise ValueError("native media write lost its original drive-manager/FD namespace")
            fields = ("pool_id", "path", "device", "inode", "backing_path", "backing_device", "backing_inode", "physical_group")
            original = tuple(self.lease.grant[name] for name in fields)
            if not any(tuple(grant[name] for name in fields) == original for grant, _choice in manager._selected()):
                raise ValueError("native media new write requires its currently authorized and selected original drive")
        elif (type(self.lease) is not _PolicyResourceLease or type(self.lease._lease) is not SharedAllocationLease
                or not self.effects.owns_local_storage_path(self.path)):
            raise ValueError("native media new write lost its original actual local allocation")
        if self.directory_identity is not None:
            from .ultra_state_store import _safe_ancestors
            _safe_ancestors(self.path.parent)
            directory = self.path.parent.lstat()
            if (not stat.S_ISDIR(directory.st_mode) or stat.S_ISLNK(directory.st_mode)
                    or int(getattr(directory, "st_file_attributes", 0)) & 0x400
                    or (directory.st_dev, directory.st_ino) != self.directory_identity):
                raise ValueError("native media new write changed its original actual directory")

    def require_write(self, owner):
        """Fresh write admission ONLY; never used to retire an old held FD."""
        self.require_custody(); self.effects.require_storage_context()
        if owner is not self.owner or self.completion is not None or self.discard is not None:
            raise ValueError("native media new write is not its actual running original owner")
        self._require_current_write_grant()
        if self.handle is not None:
            current, named = os.fstat(self.handle.fileno()), self.path.lstat()
            if (self.handle.closed or not stat.S_ISREG(named.st_mode) or stat.S_ISLNK(named.st_mode) or current.st_nlink != 1
                    or self.file_identity != (current.st_dev, current.st_ino) or _identity(current) != _identity(named)):
                raise ValueError("native media new write changed its original actual FD/name")
        return self

    def bind_reservation(self, lease, path):
        from .drive_pool import PlacedSpillLease
        from .shared_resource_ledger import SharedAllocationLease
        from .offload import _PolicyResourceLease
        self.require_custody(); self.effects.require_storage_context()
        if self.lease is None:
            self.lease, self.path = lease, Path(path)  # Strong custody BEFORE grant/SQLite/FS checks.
        elif self.lease is not lease or self.path != Path(path):
            raise ValueError("native storage cannot replace its original returned reservation/path")
        if type(lease) is PlacedSpillLease:
            manager = None if self.policy.device_resources is None else self.policy.device_resources._drive_pool
            if lease.manager is not manager or not lease.owns_path(self.path):
                raise ValueError("native storage lost its actual current manager/picker grant")
            if not any(grant["pool_id"] == lease.grant["pool_id"] for grant, _choice in manager._selected()):
                raise ValueError("native storage has no current selected local drive pool")
            quota = lease.quota
        elif type(lease) is _PolicyResourceLease and type(lease._lease) is SharedAllocationLease:
            quota = lease._lease
            if not self.effects.owns_local_storage_path(self.path):
                raise ValueError("native local storage escaped its actual original brain/cache namespace")
        else: raise TypeError("native media storage requires its actual returned spill lease")
        required_metadata = 32768 + len(str(self.path).encode("utf-8")) * 16
        if required_metadata > self.metadata_bytes:
            self.metadata_extra.append(self._admit_metadata(("path", required_metadata), required_metadata - self.metadata_bytes,
                "native media exact returned path/drive descriptor"))
            self.metadata_bytes = required_metadata
        self._require_current_write_grant()  # AFTER every fallible metadata/RCC admission callback.
        if quota.ledger is not self.policy.shared_ledger or quota.kind != "spill":
            raise ValueError("native storage changed its original actual ledger/spill owner")
        directory = self.path.parent.lstat()
        if not stat.S_ISDIR(directory.st_mode) or stat.S_ISLNK(directory.st_mode) or int(getattr(directory, "st_file_attributes", 0)) & 0x400:
            raise ValueError("native storage reservation has an unowned directory")
        self.directory_identity = directory.st_dev, directory.st_ino
        if self._lease_origin is None: self._lease_origin = lease, self.path
        lease.bind_path(self.path)  # Registration retains the returned lease BEFORE this callback.
        self._require_current_write_grant()
        quota.ledger.prepare_native_media_data(self)
        if self.role != "descriptor": self.effects.record_storage_data(self, "reserved")
        self.phase = "reservation-bound"

    def bind_open_file(self, handle):
        self.require_custody(); self.effects.require_storage_context()
        if self.handle is None: self.handle = handle  # BEFORE any fstat/ledger callback or first truncate/write.
        elif self.handle is not handle: raise ValueError("native storage cannot replace its original opened file")
        if self.lease is None or self.path is None: raise RuntimeError("native file opened without its actual retained reservation")
        current, named = os.fstat(handle.fileno()), self.path.lstat()
        if (not stat.S_ISREG(current.st_mode) or not stat.S_ISREG(named.st_mode) or stat.S_ISLNK(named.st_mode)
                or current.st_nlink != 1 or _identity(current) != _identity(named)
                or self.directory_identity != (self.path.parent.lstat().st_dev, self.path.parent.lstat().st_ino)):
            raise ValueError("native media opened another backing instead of its retained owned file")
        identity = current.st_dev, current.st_ino
        if self.file_identity is not None and self.file_identity != identity:
            raise ValueError("native media changed its original FD/inode")
        self.file_identity = identity
        if self._file_origin is None: self._file_origin = handle, identity
        quota = self.lease.quota if hasattr(self.lease, "quota") else self.lease._lease
        quota.ledger.bind_native_media_data(self)
        if self.role != "descriptor": self.effects.record_storage_data(self, "bound")
        self.phase = "file-bound"

    def open_backing(self):
        from .drive_pool import PlacedSpillLease
        self.require_custody(); self.effects.require_storage_context()
        self._require_current_write_grant()  # Cached grant/owns_path is not current drive access.
        if self.handle is None:
            if self.raw_descriptor is None:
                if type(self.lease) is PlacedSpillLease:
                    descriptor = self.lease.open(os.O_RDWR)
                else:
                    descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
                self.raw_descriptor = descriptor  # BEFORE FileIO construction or a subsequent ledger callback.
            self.handle = os.fdopen(self.raw_descriptor, "r+b", buffering=0)
        elif self.handle.closed:
            raise RuntimeError("native storage cannot reopen a retired original FD")
        self.bind_open_file(self.handle)
        return self.handle

    def accounting_binding(self):
        """Original actual objects + closed scalars; never a JSON issuer."""
        from .drive_pool import PlacedSpillLease
        from .shared_resource_ledger import SharedAllocationLease
        from .offload import _PolicyResourceLease
        self.require_custody()
        lease = self.lease
        if type(lease) is PlacedSpillLease:
            manager = None if self.policy.device_resources is None else self.policy.device_resources._drive_pool
            if lease.manager is not manager or not lease.owns_path(self.path): raise ValueError("native retained data lost its actual picker/manager owner")
            quota, pool = lease.quota, lease.grant["pool_id"]
        elif type(lease) is _PolicyResourceLease and type(lease._lease) is SharedAllocationLease:
            quota, pool = lease._lease, None
            if not self.effects.owns_local_storage_path(self.path): raise ValueError("native retained local data escaped its actual original namespace")
        else: raise TypeError("native retained data has no actual original spill lease")
        if quota.ledger is not self.policy.shared_ledger or quota.kind != "spill": raise ValueError("native retained data changed its real ledger")
        owner, operation, intent, namespace = self.identity
        if owner != self.policy.shared_resource_owner_id: raise ValueError("native retained data changed its actual quota owner")
        return quota, (quota.token, owner, operation, intent, namespace, self.ordinal, self.role, pool, str(self.path),
            str(self.directory_identity[0]), str(self.directory_identity[1]))

    def retain_close(self, owner):
        self.require_custody()
        if owner is not self.owner: raise ValueError("native media close changed its actual original storage owner")
        if self.completion is None and self.discard is None:
            self.phase = "retained"  # Original attempt keeps bytes/FD/charge; NOT a successful outcome.
            return True
        self._close_terminal()
        return True

    def _close_terminal(self):
        # Set only by an actual original completion/discard below. Never use
        # the caller's cancelled/closed flags, PID death or descriptor JSON.
        self.require_custody()
        if self.completion is None and self.discard is None: raise RuntimeError("native storage has no actual terminal cleanup fate")
        handle = self.handle
        if handle is not None and not handle.closed:
            current = os.fstat(handle.fileno())
            if self.file_identity != (current.st_dev, current.st_ino): raise ValueError("native terminal cleanup lost its original FD")
            handle.close()
        elif handle is None and self.raw_descriptor is not None:
            os.close(self.raw_descriptor)
        self.handle = None
        self.raw_descriptor = None
        if self.path is not None and self.role != "artifact" and not (self.role == "descriptor" and self.discard is not None):
            try: current = self.path.lstat()
            except FileNotFoundError: current = None
            if current is not None:
                if (not stat.S_ISREG(current.st_mode) or stat.S_ISLNK(current.st_mode) or current.st_nlink != 1
                        or self.file_identity != (current.st_dev, current.st_ino)):
                    raise ValueError("native terminal cleanup will not unlink an unknown/aliased backing")
                if self.discard is not None:
                    self.discard.prepared.require_before_unlink(self, current)
                if self._removal is None: self._removal = self.path, self.file_identity, current.st_size
                self.path.unlink()
            if self._removal is not None and self.role in ("canvas", "encoded"):
                self.removed_files, self.removed_bytes = 1, self._removal[2]
        if self.lease is not None:
            if self.directory_identity is None:
                if self.file_identity is not None or self.path is not None and self.path.exists():
                    raise RuntimeError("unbound original allocation has uncertain data; retain its exact owner")
                self.lease.release()  # Genuine returned, never-opened original quota; no retention row was prepared.
            else:
                quota = self.lease.quota if hasattr(self.lease, "quota") else self.lease._lease
                quota.ledger.retire_native_media_data(self, self.completion if self.completion is not None else self.discard)
                self.lease.backing_closed()
                # Audit AFTER actual backing+ledger return ACKs. Failure retains
                # this exact terminal actor/lease; missing bound data will not
                # export until this original audit append actually settles.
                if self.role != "descriptor": self.effects.record_storage_data(self, "retired")
            self.lease = None
        for admission in self.spill_admissions.values(): admission.release()
        self.spill_admissions.clear()
        self._retire_metadata()
        self.owner.handle = self.owner.lease = None
        self.owner.closed = True
        if hasattr(self.owner, "cancelled"): self.owner.cancelled = None
        self.owner._inherited_storage = None
        self.phase = "retired"

    def finish(self, fate):
        if self.phase == "retired":
            if fate is not self.completion and fate is not self.discard: raise ValueError("native storage cleanup ACK changed its original terminal fate")
            return
        kind = require_native_media_storage_terminal(self, fate)
        if kind == "completion": self.completion = fate
        else: self.discard = fate
        self.phase = "retiring"
        self._close_terminal()

    def rebind_artifact_name(self, path):
        """Own metadata-only rename, never a new content seal or alias grant."""
        self.require_custody()
        if self.role != "artifact" or self.handle is None or self.handle.closed or self.path.parent != Path(path).parent:
            raise ValueError("native artifact name transition lost its actual original writer")
        current, named = os.fstat(self.handle.fileno()), Path(path).lstat()
        if (self.file_identity != (current.st_dev, current.st_ino) or _identity(current) != _identity(named)
                or current.st_nlink != 1 or self.owner.sha256 is None or Path(path).stem != self.owner.sha256):
            raise ValueError("native artifact name transition changed its exact original bytes/inode")
        if self._rename_origin is None: self._rename_origin = self.path, Path(path)
        elif self._rename_origin[1] != Path(path): raise ValueError("native artifact cannot replace its original metadata-only rename")
        old = self._rename_origin[0]
        self.path = self.owner.path = Path(path)
        self._lease_origin = self.lease, self.path
        quota = self.lease.quota if hasattr(self.lease, "quota") else self.lease._lease
        quota.ledger.rebind_native_media_data(self, old)
        self.lease.commit(path=self.path, promised_bytes=self.owner.promised, retain_open_backing=True)
        self._rename_origin = None


def require_native_media_storage_registration(value):
    if type(value) is not NativeMediaStorageRegistration or value not in _STORAGE_REGISTRATIONS:
        raise TypeError("native DATA retention requires its actual original storage registration")
    return value.require_custody()


class NativeMediaStorageDiscardFate:
    """Private explicit-discard receipt shape, NEVER Stop/failure/PID death.

    No public/JSON issuer is provided. A genuine explicit-discard control must
    own this separate key/boundary before it can release retained allocations.
    """
    def __init__(self, key, prepared):
        effects = prepared.effects
        if (key is not _STORAGE_DISCARD_KEY or prepared not in _DISCARD_TARGETS or effects not in _EFFECTS
                or prepared.authorization is None or not prepared.authorization.verified):
            raise TypeError("native storage discard needs its actual explicit original issuer")
        prepared.require_custody(); effects.producer_exit.require(effects)
        self.effects, self.identity, self.prepared = effects, prepared.identity, prepared
        effects._explicit_storage_discard = self
        _STORAGE_DISCARDS.add(self)


class _NativeMediaProducerExit:
    """Only the original permit's real execution-finally may acknowledge it."""
    def __init__(self, key, effects, permit):
        from .ultra_inherited_imagination_generation import (OriginalInheritedImaginationGeneration,
            DeferredInheritedImaginationGeneration, _PERMITS, _ACTIVE)
        if (key is not _STORAGE_KEY or effects not in _EFFECTS or permit not in _PERMITS
                or type(permit) not in (OriginalInheritedImaginationGeneration, DeferredInheritedImaginationGeneration)
                or _ACTIVE.get() is not permit or not permit.running
                or effects.job is not (permit.job if type(permit) is OriginalInheritedImaginationGeneration else permit.operation)):
            raise TypeError("native media EXIT has no original active producer/permit")
        self.effects, self.permit, self.thread = effects, permit, threading.get_ident()
        self.exited = False
        self.origin = effects, permit, self.thread
        _PRODUCER_EXITS.add(self)

    def acknowledge(self, permit):
        from .ultra_inherited_imagination_generation import _ACTIVE
        if (self not in _PRODUCER_EXITS or self.origin != (self.effects, self.permit, self.thread) or permit is not self.permit
                or threading.get_ident() != self.thread or _ACTIVE.get() is permit or permit.running):
            raise ValueError("native media EXIT precedes its actual original execution finally")
        self.exited = True  # Callback-free real EXIT, not a Source/Root commit or discard permission.

    def require(self, effects):
        if (self not in _PRODUCER_EXITS or self.origin != (self.effects, self.permit, self.thread)
                or effects is not self.effects or not self.exited or self.permit.running or threading.get_ident() != self.thread):
            raise ValueError("native retained data still owns its original in-flight producer")
        return self


class _NativeDiscardAuthorization:
    """Fresh plain Main intent, not original generate approval/flags."""
    def __init__(self, prepared, execution_id, raw_sha):
        import re
        if (prepared not in _DISCARD_TARGETS or type(execution_id) is not str
                or re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", execution_id) is None
                or type(raw_sha) is not str or re.fullmatch(r"[a-f0-9]{64}", raw_sha) is None):
            raise ValueError("native discard has no new explicit Main execution receipt")
        self.prepared, self.execution_id, self.raw_sha = prepared, execution_id, raw_sha
        self.path = prepared.root.engine_path / "operational-tool-intents" / (execution_id + ".json")
        self.descriptor = self.file = self.before = None
        self.verified = False

    def require(self):
        if (self.file is None or self.file.closed or self.path.is_symlink()
                or self.before != _identity(os.fstat(self.file.fileno())) or self.before != _identity(self.path.lstat())):
            raise ValueError("native discard lost its exact original explicit intent FD/name")

    def open(self):
        from .ultra_state_store import _safe_ancestors
        _safe_ancestors(self.path.parent)
        if self.file is None:
            if self.before is None:
                info = self.path.lstat()
                if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 65536:
                    raise ValueError("explicit discard intent is not its bounded plain metadata file")
                self.before = _identity(info)
            if self.descriptor is None:
                self.descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            self.file = os.fdopen(self.descriptor, "rb", buffering=0)
        self.require()
        self.prepared._admit_metadata(("discard-auth", self.execution_id), self.before[2] * 24 + 196608,
            "actual new operator-discard authorization bytes")
        self.require()
        self.file.seek(0); raw = self.file.read(self.before[2] + 1)
        self.require()
        if len(raw) != self.before[2] or hashlib.sha256(raw).hexdigest() != self.raw_sha:
            raise ValueError("explicit discard intent differs from its original Main raw-byte receipt")
        value = json.loads(raw.decode("utf-8"))
        expected = {"target": self.prepared.target}
        if (type(value) is not dict or value.get("format") != "omni-authorized-tool-intent"
                or type(value.get("formatVersion")) is not int or value["formatVersion"] != 1
                or value.get("id") != self.execution_id or value.get("brainId") != self.prepared.root.brain_id
                or value.get("requestId") != "media-discard-" + self.prepared.target["discardNonce"]
                or value.get("toolId") != "modality.imagine" or value.get("action") != "discard-retained-data"
                or value.get("state") != "authorized-before-side-effects" or value.get("permission") != "ask"
                or value.get("permissionRevision") != "explicit-local-media-discard-v1"
                or "nativeEffect" in value or "nativeClaim" in value or value.get("argumentSha256") != digest(expected)
                or value.get("argumentKeys") != ["target"] or value.get("rawArgumentValuesRetained") is not False):
            raise ValueError("discard needs its NEW explicit reviewed plain intent, never generate permission or Stop")
        self.verified = True

    def close(self):
        if self.file is not None: self.file.close(); self.file = None; self.descriptor = None
        elif self.descriptor is not None: os.close(self.descriptor); self.descriptor = None


def _fixed_storage_retirement(registration, effects):
    """Historical cleanup DATA only, after actual release/audit ACKs."""
    if (type(registration) is not NativeMediaStorageRegistration or registration not in _STORAGE_REGISTRATIONS
            or registration.effects is not effects or registration.phase != "retired"
            or registration._origin != (effects, registration.owner, registration.policy, registration.expected_bytes,
                registration.role, registration.ordinal, registration.identity)):
        return False
    if (type(registration.completion) is UltraInheritedImaginationDelivery and registration.completion in _DELIVERIES
            and _DELIVERY_RETIREMENTS.get(registration.completion) is not None): return True
    fate = registration.discard
    return (type(fate) is NativeMediaStorageDiscardFate and fate in _STORAGE_DISCARDS and fate.effects is effects
        and fate.identity == registration.identity and effects._explicit_storage_discard is fate)


class _NativeMediaDiscardTarget:
    """One actual exited producer's prepared DATA disposition, not a Source."""
    # Reuse the exact canonical pre-return RAM custody implementation. This
    # owner has its OWN private issuance/origin and leases, not a shaped Reg.
    _admit_metadata = NativeMediaStorageRegistration._admit_metadata
    _metadata_lower = NativeMediaStorageRegistration._metadata_lower
    _resolve_metadata_admission = NativeMediaStorageRegistration._resolve_metadata_admission
    _retire_metadata = NativeMediaStorageRegistration._retire_metadata

    def __init__(self, key, worker, holder, effects, turn_id, action_id, owner_nonce, authorization_id):
        from .brain_lease import BrainOwnerLease
        if key is not _STORAGE_KEY or effects not in _EFFECTS or effects.producer_exit is None:
            raise TypeError("native discard prepare has no genuine original producer/effects owner")
        effects.producer_exit.require(effects)
        self.worker, self.root, self.holder, self.effects = worker, effects.root, holder, effects
        self.root_ref, self.worker_ref = weakref.ref(self.root), weakref.ref(worker)
        self.policy, self.thread = self.root.resource_policy, threading.get_ident()
        self.owner_lease = worker._brain_leases.get(self.root.brain_id)
        if type(self.owner_lease) is not BrainOwnerLease: raise ValueError("discard needs its same actual exclusive loaded owner")
        self.turn_id, self.action_id, self.owner_nonce, self.authorization_id = turn_id, action_id, owner_nonce, authorization_id
        if not effects.storage: raise ValueError("the actual native producer has no retained temporary allocation")
        self.identity = effects.storage[0].identity
        self.registrations = None
        self.discard_nonce, self.target, self.snapshots = uuid.uuid4().hex, None, []
        self.authorization = self.fate = self.result = None
        self.metadata_admissions, self.metadata_extra, self.metadata_lease = {}, [], None
        self.phase, self.busy = "preparing", False
        self.request_scope = None
        self.origin = worker, self.root, effects, self.policy, self.owner_lease, self.thread, self.identity
        _DISCARD_TARGETS.add(self)
        effects.prepared_discard = self  # BEFORE any RAM/FS admission or target materialization.

    def require_custody(self):
        if self.result is not None:
            worker, root = self.worker_ref(), self.root_ref()
            if (self not in _DISCARD_TARGETS or worker is None or root is None or worker.brains.get(self.target["brainId"]) is not root
                    or threading.get_ident() != self.thread or self.request_scope is None or worker._active_request != self.request_scope
                    or worker._native_imagination_discard_targets.get((self.target["brainId"], self.discard_nonce)) is not self):
                raise ValueError("retired native discard ACK changed its exact original owner/request")
            return self  # Fixed cleanup DATA only; no Source/lease/frame reread or new grant.
        if (self not in _DISCARD_TARGETS or self.origin != (self.worker, self.root, self.effects, self.policy, self.owner_lease, self.thread, self.identity)
                or threading.get_ident() != self.thread or self.effects.prepared_discard is not self
                or self.worker.brains.get(self.root.brain_id) is not self.root
                or self.worker._brain_leases.get(self.root.brain_id) is not self.owner_lease
                or self.request_scope is None or self.worker._active_request != self.request_scope
                or self.request_scope[0] not in ("prepare_inherited_imagination_discard", "discard_inherited_imagination_data")):
            raise ValueError("native discard lost its actual prepared loaded-owner custody")
        self.owner_lease.assert_exclusive()
        if self.result is None:
            current = self.worker._native_imagination_jobs.get((self.root.brain_id, self.action_id))
            retired = self.registrations is not None and all(_fixed_storage_retirement(value, self.effects) for value in self.registrations)
            if (not retired and current is not self.holder
                    and not (type(current) is UltraInheritedImaginationDelivery and current in _DELIVERIES and current.effects is self.effects)):
                raise ValueError("native discard target no longer has the same genuine retained effects")
            self.effects.producer_exit.require(self.effects)
        return self

    def prepare(self):
        from .ultra_inherited_imagination_files import validate_discard_target
        self.require_custody()
        if self.target is not None: return copy.deepcopy(self.target)
        self.metadata_lease = self._admit_metadata("discard-target", 196608 + len(self.effects.storage) * 4096,
            "original exited media discard target/FD census")
        self.require_custody()
        if self.registrations is None: self.registrations = tuple(self.effects.storage)
        if self.snapshots: self._require_reviewed_files()  # Same captured prefix, never a fresh baseline.
        temporary_files = temporary_bytes = artifact_files = artifact_bytes = 0
        for registration in self.registrations[len(self.snapshots):]:
            registration.require_custody()
            path = registration.path
            try: info = None if path is None else path.lstat()
            except FileNotFoundError: info = None
            if info is not None:
                if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
                        or registration.file_identity != (info.st_dev, info.st_ino)
                        or registration.role in ("canvas", "encoded") and info.st_nlink != 1):
                    raise ValueError("discard census refuses an unknown/aliased original temporary file")
            elif registration.file_identity is not None:
                raise ValueError("discard census has uncertain disappearance of its original bound file")
            self.snapshots.append((registration, path, None if info is None else _identity(info)))
        for registration, _path, before in self.snapshots:
            if before is None: continue
            if registration.role in ("canvas", "encoded"): temporary_files += 1; temporary_bytes += before[2]
            elif registration.role == "artifact": artifact_files += 1; artifact_bytes += before[2]
        target = {"format": "omni-ultra-native-media-discard-target", "version": 1, "brainId": self.root.brain_id,
            "streamId": self.turn_id, "neuralActionId": self.action_id, "operationId": self.identity[1],
            "authorizationExecutionId": self.authorization_id, "intentSha256": self.identity[2], "ownerNonce": self.owner_nonce,
            "discardNonce": self.discard_nonce, "temporaryFiles": temporary_files, "temporaryBytes": temporary_bytes,
            "preservedArtifactFiles": artifact_files, "preservedArtifactBytes": artifact_bytes}
        target["targetSha256"] = digest(target)
        self.target = validate_discard_target(target)
        self.phase = "prepared"
        return copy.deepcopy(self.target)

    def _require_reviewed_files(self):
        for registration, path, before in self.snapshots:
            if _fixed_storage_retirement(registration, self.effects): continue
            registration.require_custody()
            if registration.path != path: raise ValueError("discard changed its reviewed original path")
            try: current = None if path is None else path.lstat()
            except FileNotFoundError: current = None
            if (before is None) != (current is None) or current is not None and (
                    not stat.S_ISREG(current.st_mode) or stat.S_ISLNK(current.st_mode)
                    or (current.st_dev, current.st_ino) != registration.file_identity
                    or registration.role in ("canvas", "encoded") and (_identity(current) != before or current.st_nlink != 1)):
                raise ValueError("discard target changed after operator review; original evidence is retained")

    def require_before_unlink(self, registration, current):
        """Exact still-reviewed file at THIS destructive step, not a rebase."""
        self.require_custody()
        if (self.fate is None or self.fate not in _STORAGE_DISCARDS or self.fate.prepared is not self
                or registration.discard is not self.fate or self.phase != "retiring"):
            raise ValueError("native removal has no actual original reviewed discard fate")
        selected = next((row for row in self.snapshots if row[0] is registration), None)
        if (selected is None or selected[1] != registration.path or selected[2] is None
                or _identity(current) != selected[2] or current.st_nlink != 1):
            raise ValueError("a later reviewed temporary file changed before its destructive unlink; retain exact cleanup")

    def commit(self, params):
        from .ultra_inherited_imagination_files import validate_discard_target
        self.require_custody()
        target = validate_discard_target(params["target"])
        if target != self.target: raise ValueError("discard command changed its actual original reviewed target")
        execution, raw_sha = params["discardExecutionId"], params["discardIntentSha256"]
        if self.authorization is None: self.authorization = _NativeDiscardAuthorization(self, execution, raw_sha)
        elif (self.authorization.execution_id, self.authorization.raw_sha) != (execution, raw_sha):
            raise ValueError("discard retry changed its original explicit operator intent")
        if self.result is not None: return dict(self.result)
        if self.busy: raise RuntimeError("native discard cannot recursively enter its original cleanup")
        self.busy = True
        try:
            retired = all(_fixed_storage_retirement(value, self.effects) for value in self.registrations)
            if self.fate is None:
                self.authorization.open(); self.require_custody(); self._require_reviewed_files()
                if not retired:
                    prior = self.effects._explicit_storage_discard
                    self.fate = (prior if type(prior) is NativeMediaStorageDiscardFate and prior in _STORAGE_DISCARDS and prior.prepared is self else
                        NativeMediaStorageDiscardFate(_STORAGE_DISCARD_KEY, self))
                self.phase = "retiring"  # Exact fresh intent/real EXIT, BEFORE first fallible removal.
            if not retired: self.effects.close_backings(self.fate)
            files = sum(value.removed_files for value in self.registrations)
            byte_count = sum(value.removed_bytes for value in self.registrations)
            if (files, byte_count) != (self.target["temporaryFiles"], self.target["temporaryBytes"]):
                raise RuntimeError("original native discard retains an incomplete/changed reviewed tally")
            self.authorization.close(); self._retire_metadata()
            self.result = {"format": "omni-ultra-native-media-discarded", "version": 1,
                **{name: self.target[name] for name in ("brainId", "streamId", "neuralActionId", "operationId", "ownerNonce", "discardNonce", "targetSha256")},
                "discardExecutionId": execution, "retiredFiles": files, "retiredBytes": byte_count}
            self.phase = "retired"
            self.snapshots.clear(); self.registrations = None
            self.worker = self.root = self.holder = self.effects = self.policy = self.owner_lease = self.origin = None
            return dict(self.result)  # Same exact cleanup ACK only; never Source or generation permission.
        finally: self.busy = False


def require_native_media_storage_terminal(registration, fate):
    registration = require_native_media_storage_registration(registration)
    effects = registration.effects
    if type(fate) is UltraInheritedImaginationDelivery and fate in _DELIVERIES:
        issued = _DELIVERY_RETIREMENTS.get(fate)
        if (issued is None or fate.effects is not effects or fate.accepted_receipt != issued[1] or fate.target != issued[0]
                or fate.root.brain_id != registration.identity[0] or fate.data_job_id != registration.identity[1]
                or fate.intent_sha != registration.identity[2]):
            raise ValueError("native storage completion has no actual same original Main publication/retirement receipt")
        return "completion"
    if type(fate) is NativeMediaStorageDiscardFate and fate in _STORAGE_DISCARDS:
        if fate.effects is not effects or effects._explicit_storage_discard is not fate or fate.identity != registration.identity:
            raise ValueError("native storage discard changed its original actual operation")
        return "discard"
    raise TypeError("native DATA retention cannot retire from Stop/failure/serialized terminal flags")


class _ArtifactEffects:
    """Exact strong job-owned file sink using the actual same ResourcePolicy."""
    private = True
    def __init__(self, job, directory):
        if not (type(job) is UltraInheritedImaginationJob and job in _JOBS):
            from .ultra_inherited_imagination_deferred import require_deferred_media_operation
            require_deferred_media_operation(job)
        self.job, self.directory = job, directory
        self.identity, self.files = _identity(directory.lstat()), []
        self.root, self.source = job.root, job.source
        self.storage = []
        self._explicit_storage_discard = None
        self.producer_exit = None
        self.prepared_discard = None
        self.storage_manifest = None
        self.storage_manifest_bytes, self.storage_manifest_rows = 0, {}
        self.storage_manifest_sha256 = hashlib.sha256(b"").hexdigest()
        self.storage_manifest_pending = None
        self.resource_paused = False
        _EFFECTS.add(self)

    def begin_producer(self, permit):
        if self.producer_exit is not None: raise RuntimeError("original native media producer cannot enter twice")
        self.producer_exit = _NativeMediaProducerExit(_STORAGE_KEY, self, permit)

    def end_producer(self, permit):
        if self.producer_exit is None: raise RuntimeError("native media has no original prepared EXIT owner")
        self.producer_exit.acknowledge(permit)

    def brain(self): return self.job.source

    def require_storage_context(self):
        from .ultra_inherited_imagination_generation import _ACTIVE, require_imagination_generation_permit, OriginalInheritedImaginationGeneration
        if self not in _EFFECTS or self.job is None: raise RuntimeError("sealed inherited effects cannot allocate new storage")
        permit = require_imagination_generation_permit(_ACTIVE.get(), self.source)
        actual = permit.job if type(permit) is OriginalInheritedImaginationGeneration else permit.operation
        if actual is not self.job or not self.job.started or self.root.resource_policy is not self.source.resource_policy:
            raise ValueError("native storage has no actual original running producer/current RCC owner")
        permit.require_origin(permit.choice if type(permit) is OriginalInheritedImaginationGeneration else permit.owner)
        return self

    def storage_identity(self):
        from .ultra_inherited_imagination_files import native_data_operation_id
        if type(self.job) is UltraInheritedImaginationJob:
            data, authorization = self.job.intent.record, self.job.authorization
        else: data, authorization = self.job.owner.intent_record, self.job.owner.authorization
        if authorization is None or not authorization.verified: raise ValueError("native storage has no original Main authorization")
        authorization.require()
        return (self.root.brain_id, native_data_operation_id(self.root.brain_id, data["rootExecutionId"], data["rootActionId"], authorization.execution_id),
            digest(data), "inherited-imagination/" + data["rootExecutionId"] + "/" + data["rootActionId"])

    def record_storage_data(self, registration, state):
        registration = require_native_media_storage_registration(registration)
        if registration.effects is not self or state not in ("planned", "reserved", "bound", "retired"):
            raise ValueError("native storage descriptor changed its actual original owner/fate")
        if state == "retired":
            require_native_media_storage_terminal(registration, registration.completion if registration.completion is not None else registration.discard)
        else: self.require_storage_context()
        key = registration.ordinal, state
        if key in self.storage_manifest_rows: return  # Only after this append's actual commit RETURN ACK.
        _, operation, intent, namespace = registration.identity
        row = {"format": "omni-ultra-native-media-storage-data", "version": 1, "operationId": operation,
            "intentSha256": intent, "ordinal": registration.ordinal, "role": registration.role, "state": state,
            "logicalPath": None if registration.role == "artifact" else "intermediates/" + str(registration.ordinal) + ".activity"}
        if state == "retired" and registration.discard is not None:
            prepared = registration.discard.prepared
            row["retirement"] = {"format": "omni-ultra-native-media-retirement", "version": 1, "kind": "operator-discard",
                "executionId": prepared.authorization.execution_id, "intentSha256": prepared.authorization.raw_sha,
                "targetSha256": prepared.target["targetSha256"], "discardNonce": prepared.target["discardNonce"]}
        encoded = (canonical(row) + "\n").encode("utf-8")
        if self.storage_manifest is None:
            path = self.root.engine_path / namespace / "pending-files.jsonl"
            self.artifact_directory()
            self.storage_manifest = _NativeStorageDataFile(_STORAGE_KEY, self, path)
        writer = self.storage_manifest
        if type(writer) is not _NativeStorageDataFile or writer not in _STORAGE_DATA_WRITERS or writer.effects is not self:
            raise ValueError("native storage DATA lost its actual original descriptor writer")
        if writer.handle is None:
            writer.open()  # Exact original owner/registration retained BEFORE admission/open.
        if self.storage_manifest_pending is None:
            # Fixed original append bytes and extent BEFORE any reserve/FS callback.
            self.storage_manifest_pending = [key, row, encoded, self.storage_manifest_bytes, None]
        pending = self.storage_manifest_pending
        if pending[:4] != [key, row, encoded, self.storage_manifest_bytes]:
            raise ValueError("native storage DATA has an unfinished different original append")
        current_bytes, _expected_sha = self._require_storage_data_append(writer, pending)
        if pending[4] is None:
            terminal = registration.completion if registration.completion is not None else registration.discard
            lease = writer.registration.admit_spill(("append", key), len(encoded) + 65536,
                "native original pending DATA append allocation", terminal=terminal if state == "retired" else None)
            pending[4] = lease
            writer.append_leases.append(lease)  # BEFORE bind/commit; no replacement on lost ACK.
        lease = pending[4]
        lease.bind_path(writer.path)
        current_bytes, _expected_sha = self._require_storage_data_append(writer, pending)
        writer.handle.seek(current_bytes)
        view = memoryview(encoded)[current_bytes - self.storage_manifest_bytes:]
        while view:
            written = writer.handle.write(view)
            if not written: raise OSError("native storage DATA descriptor made no progress")
            view = view[written:]
        os.fsync(writer.handle.fileno())
        if self._require_storage_data_append(writer, pending)[0] != self.storage_manifest_bytes + len(encoded):
            raise ValueError("native storage DATA append has not reached its exact original extent")
        lease.commit(path=writer.path, promised_bytes=self.storage_manifest_bytes + len(encoded), retain_open_backing=True)
        _size, expected_sha = self._require_storage_data_append(writer, pending)
        # Callback-free fixed append ACK. No fresh baseline of unknown bytes.
        self.storage_manifest_sha256 = expected_sha
        self.storage_manifest_bytes += len(encoded)
        self.storage_manifest_rows[key] = row
        self.storage_manifest_pending = None

    def _require_storage_data_append(self, writer, pending):
        registration = require_native_media_storage_registration(writer._inherited_storage)
        if registration.effects is not self or registration.role != "descriptor" or writer.handle is None or writer.handle.closed:
            raise ValueError("native storage DATA append lost its original registered FD")
        registration._require_current_write_grant()
        handle, path = writer.handle, writer.path
        current, named = os.fstat(handle.fileno()), path.lstat()
        start, encoded = pending[3], pending[2]
        if (not stat.S_ISREG(named.st_mode) or stat.S_ISLNK(named.st_mode) or current.st_nlink != 1
                or registration.file_identity != (current.st_dev, current.st_ino) or _identity(current) != _identity(named)
                or current.st_size < start or current.st_size > start + len(encoded)):
            raise ValueError("native storage DATA changed outside its original exact append")
        handle.seek(0); checksum, remaining = hashlib.sha256(), start
        while remaining:
            block = handle.read(min(65536, remaining))
            if not block: raise ValueError("native storage DATA lost its original committed prefix")
            checksum.update(block); remaining -= len(block)
        if checksum.hexdigest() != self.storage_manifest_sha256:
            raise ValueError("native storage DATA changed its original committed prefix bytes")
        suffix = handle.read(len(encoded) + 1)
        if suffix != encoded[:current.st_size - start]:
            raise ValueError("native storage DATA partial append differs from its original immutable bytes")
        if _identity(os.fstat(handle.fileno())) != _identity(current) or _identity(path.lstat()) != _identity(current):
            raise ValueError("native storage DATA changed during bounded append reconciliation")
        checksum.update(encoded)
        return current.st_size, checksum.hexdigest()

    def owns_local_storage_path(self, path):
        writer = self.storage_manifest
        if (type(writer) is _NativeStorageDataFile and writer in _STORAGE_DATA_WRITERS and writer.effects is self
                and writer._inherited_storage is not None and writer.path == path
                and path == self.root.engine_path / writer._inherited_storage.identity[3] / "pending-files.jsonl"):
            return not path.is_symlink()
        parents = (self.directory, self.source._live_paging_cache_directory / "media-codec",
            self.source._live_paging_cache_directory / "media-activity")
        return path.parent in parents and path.name not in ("", ".", "..") and not path.is_symlink()

    def register_storage(self, owner, expected_bytes, role):
        self.require_storage_context()
        from .media_canvas import _Grid
        from .media_streaming_codec import EncodedMediaFile
        if (type(expected_bytes) is not int or expected_bytes < 0 or
                not (type(owner) is _Grid and role == "canvas" and owner.size == expected_bytes or
                    type(owner) is EncodedMediaFile and role == "encoded" and owner.promised == expected_bytes or
                    type(owner) is _NativePayloadFile and owner in _PAYLOAD_WRITERS and role == "artifact" and owner.promised == expected_bytes or
                    type(owner) is _NativeStorageDataFile and owner in _STORAGE_DATA_WRITERS and owner.effects is self
                        and role == "descriptor" and expected_bytes == 0 and self.storage_manifest is owner)
                or owner.policy is not self.root.resource_policy or owner.handle is not None or owner.lease is not None):
            raise TypeError("native storage registration needs its actual preallocation constructor")
        value = NativeMediaStorageRegistration(_STORAGE_KEY, self, owner, expected_bytes, role)
        self.storage.append(value)
        owner._inherited_storage = value  # BEFORE the first descriptor/RCC callback.
        if role == "descriptor": owner.registration = value
        value.prepare()
        return value

    def artifact_directory(self):
        if self.directory.is_symlink() or _identity(self.directory.lstat())[:2] != self.identity[:2]:
            raise ValueError("native imagination artifact directory lost its actual owner")
        return self.directory

    @contextmanager
    def payload_write(self, path, size):
        path = Path(path)
        if path.parent != self.artifact_directory() or path.is_symlink():
            raise ValueError("native imagination artifact write escaped its exact sink")
        writer = _NativePayloadFile(_STORAGE_KEY, self, path, size)
        lease = writer.lease
        row = [lease, path, writer.identity]; self.files.append(row)
        yield writer
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != size or path.is_symlink():
            raise ValueError("native imagination artifact changed its exact written extent")
        row[2] = (info.st_dev, info.st_ino)
        lease.commit(path=path, promised_bytes=size, retain_open_backing=True)

    def owns_pending_artifact(self, path):
        path = Path(path)
        if path.parent != self.artifact_directory(): return False
        for registration in self.storage:
            if registration.role != "artifact": continue
            if registration.path == path: return True
            try: named = path.lstat()
            except FileNotFoundError: continue
            if (registration.file_identity == (named.st_dev, named.st_ino)
                    and registration.owner.sha256 is not None and path.stem == registration.owner.sha256):
                registration.rebind_artifact_name(path)
                return True
        return False

    def preview(self, *_actual): pass  # No public preview callback is requested for this serial participant.
    def output(self, _role, neural):
        if not hasattr(neural, "shape"):
            raise ValueError("native media output hook received no actual neural output")

    def finalize(self, path):
        info = path.lstat()
        matches = [row for row in self.files if row[2] == (info.st_dev, info.st_ino)]
        if len(matches) != 1: raise ValueError("native imagination final bytes have no actual admitted file lease")
        matches[0][0].commit(path=path, promised_bytes=info.st_size, retain_open_backing=True)
        matches[0][1] = path
        for registration in self.storage:
            if registration.role == "artifact" and registration.file_identity == (info.st_dev, info.st_ino):
                registration.rebind_artifact_name(path)

    def close_backings(self, fate=None):
        # The DATA descriptor remains writable until every original backing's
        # real terminal cleanup ACK has been recorded. Stop never enters here.
        while any(value.role != "descriptor" for value in self.storage):
            value = next(value for value in self.storage if value.role != "descriptor")
            value.finish(fate)
            self.storage.remove(value)
        if self.storage_manifest is not None:
            writer = self.storage_manifest
            registration = writer.registration
            if registration is None: raise RuntimeError("native descriptor cleanup retains its unfinished original allocation")
            registration.finish(fate)
            while writer.append_leases:
                writer.append_leases[0].backing_closed(); writer.append_leases.pop(0)
            self.storage.remove(registration)
            self.storage_manifest = None
        while self.files:
            row = self.files[0]
            if row[2] is None:
                if row[1].exists(): raise RuntimeError("uncertain native media write retains its actual file escrow")
                row[0].release()
            else: row[0].backing_closed()
            self.files.pop(0)


class UltraInheritedImaginationJob:
    def __init__(self, key, worker, session, intent, visible_action):
        if key is not _KEY: raise TypeError("native imagination job needs its actual selected source issuer")
        self.worker, self.session, self.intent = worker, session, intent
        self.root, self.source, self.snapshot = session.root, session.brain, session.source_snapshot
        self.thread, self.phase = threading.get_ident(), "opening"
        self.root_action_id, self.source_action_id = intent.record["rootActionId"], intent.action_id
        self.intent_sha, self.visible_action = digest(intent.record), visible_action
        self.lease = self.authorization = self.permit = self.effects = self.file = None
        self.artifact_record = self.artifact_identity = self.delivery = self.failure = None
        self.cancel_requested, self.checkpoint_requested = threading.Event(), False
        self.committed_parent = None
        self.result_file = self.result_lease = self.result_identity = None
        self.metadata_leases, self.started = [], False
        self.generated_result = None
        self.source_rebound = None
        self.owner_nonce = uuid.uuid4().hex
        self.deferred_owner = None
        _JOBS.add(self)

    @property
    def key(self): return self.root.brain_id, self.root_action_id

    def require_control(self):
        if (self not in _JOBS or self.worker.brains.get(self.root.brain_id) is not self.root
                or self.worker._native_imagination_jobs.get(self.key) is not self
                or self.session.closed or self.session.root is not self.root):
            raise RuntimeError("native imagination control lost its actual loaded Worker/root/job")
        operands = _JOB_OPERANDS.get(self)
        if self.phase != "opening" and (operands is None or self.visible_action is not operands[0]
                or digest(self.visible_action) != operands[1]):
            raise ValueError("native imagination changed its originally selected source operands")

    def require_generation_boundary(self):
        self.require_control(); self.session._require()
        self.intent.require_selected(self.intent.action)
        if (threading.get_ident() != self.thread or self.session._call_depth != 1
                or self.phase not in ("authorized-current", "generating") or self.authorization is None
                or not self.authorization.verified
                or self.intent.phase != "intent-committed" or self.snapshot is not self.session.source_snapshot
                or self.intent.record["rootBrainId"] != self.root.brain_id
                or self.intent.record["rootTurnId"] != self.session.root_turn_id):
            raise RuntimeError("native media execution has no exact original-thread CURRENT checkpoint participant")
        self.authorization.require()
        from .ultra_inherited_binding import require_ultra_selected_participant
        selected = self.intent.selected_participant
        if selected is None:
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("original inherited media awaits its authentic loaded-Parent participant issuer",
                {"paused": True, "recoverable": True, "nativeInheritedImaginationUnqualified": True})
        require_ultra_selected_participant(self.root, selected)

    def prepare(self):
        from .ultra_host_activity_state import metadata_bound
        self.require_control(); self.session._require(); self.intent.require_selected(self.intent.action)
        if self.intent.phase != "intent-committed": raise RuntimeError("native media job precedes its real child/root intent CAS")
        with self.snapshot.protocol_admission():
            self.lease = self.root._ultra_native_host.resources.hooks().acquire(
                8 * 1024 * 1024 + metadata_bound(self.intent.record) * 24,
                "native inherited media result metadata and bounded file workspace")
        self.intent.require_selected(self.intent.action)
        if self.session._outward(self.intent.action) != self.visible_action:
            raise ValueError("native imagination reservation changed the original authenticated source operands")
        self.visible_action = copy.deepcopy(self.visible_action)
        _JOB_OPERANDS[self] = (self.visible_action, digest(self.visible_action), copy.deepcopy(self.visible_action["arguments"]))
        self.phase = "reserved"

    def authorize(self, params):
        self.require_control()
        if self.phase not in ("reserved", "authorized"):
            if self.authorization is not None and self.authorization.execution_id == params.get("executionId"):
                return  # Fixed same-owner ACK; no second work or grant.
            raise RuntimeError("native imagination already has an original execution owner")
        if self.authorization is None: self.authorization = _Authorization(self, params)
        elif self.authorization.execution_id != params.get("executionId"):
            raise ValueError("native imagination authorization cannot change execution identity")
        if not self.authorization.verified: self.authorization.open(params)
        else: self.authorization.require()
        self.phase = "authorized"
        self.checkpoint_requested = True

    def rebind_current(self, session):
        self.require_control()
        if session is not self.session or self.phase != "authorized" or not self.checkpoint_requested:
            raise ValueError("native imagination changed its original retained checkpoint request")
        intent = session._imagination_intents.get(self.source_action_id)
        if intent is None or digest(intent.record) != self.intent_sha or intent.phase != "intent-committed":
            raise ValueError("native imagination checkpoint lost its exact original selected intent")
        self.intent, self.source, self.snapshot = intent, session.brain, session.source_snapshot
        self.authorization.require()
        self.phase = "authorized-current"

    def cancelled(self): return self.cancel_requested.is_set() or self.worker._cooperative_cancel.is_set()

    def generate(self):
        from .ultra_state_store import _safe_ancestors
        from .ultra_app_activity import native_activity_call
        from .ultra_inherited_imagination_generation import original_imagination_generation
        self.require_generation_boundary()
        if self.started: raise RuntimeError("the actual original native media operation cannot be regenerated")
        self.started = True
        if self.cancelled(): raise InterruptedError("the exact native imagination was stopped before generation")
        directory = self.root.engine_path / "inherited-imagination" / self.session.entry["id"] / self.root_action_id / "artifacts"
        _safe_ancestors(self.root.engine_path)
        for parent in (directory.parent.parent.parent, directory.parent.parent, directory.parent, directory):
            if not parent.exists(): parent.mkdir()
            _safe_ancestors(parent)
        if (directory.parent / "result.json").exists() or any(directory.iterdir()):
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("native imagination retains an earlier unclassified artifact; it must not regenerate",
                {"paused": True, "recoverable": True, "nativeImaginationPending": True})
        self.effects = _ArtifactEffects(self, directory)
        arguments = self.intent.record["arguments"]
        try:
            with self.snapshot.mutation():
                self.snapshot.participant(self.source).require(self.source)
                self.phase = "generating"
                self.permit = original_imagination_generation(self)
                with self.permit.execution():
                    result = native_activity_call(self.source, self.source.generate_modality,
                        modality=arguments["modality"], prompt=arguments.get("prompt", ""),
                        concept_ids=arguments.get("conceptIds"), concept_id_view=arguments.get("conceptIdView"),
                        source_turn_id=arguments.get("sourceTurnId", ""),
                        settings={"outputMode": "auto", **arguments.get("settings", {})},
                        seed=self.permit.binding.seed, cancel_check=self.cancelled,
                        _ultra_inherited_imagination=self.permit)
            path = Path(result["path"])
            if path.parent != directory: raise ValueError("native media returned an artifact from another owner")
            self.effects.finalize(path)
            self.file = os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
            self.artifact_identity = _identity(os.fstat(self.file.fileno()))
            if (path.is_symlink() or _identity(path.lstat()) != self.artifact_identity
                    or _file_hash(self.file) != result["artifactSha256"]):
                raise ValueError("native media result lost its actual generated file bytes")
            portable_result = {**result, "path": path.relative_to(self.root.engine_path).as_posix()}
            self.generated_result = portable_result
            count, checksum = 0, hashlib.sha256()
            for block in _canonical_chunks(portable_result): count += len(block); checksum.update(block)
            result_sha = checksum.hexdigest()
            from .ultra_host_activity_state import metadata_bound
            self.metadata_leases.append(self.root._ultra_native_host.resources.hooks().acquire(
                metadata_bound(portable_result) * 24 + 262144, "native inherited media canonical result publication metadata"))
            self.permit.require_origin(self.intent.choice)
            result_path = directory.parent / "result.json"
            self.result_lease = self.root.resource_policy.reserve_spill(count + 65536,
                "native inherited media immutable canonical result file")
            self.result_file = os.fdopen(os.open(result_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600), "r+b", buffering=0)
            actual, total = hashlib.sha256(), 0
            for block in _canonical_chunks(portable_result):
                actual.update(block); total += len(block)
                view = memoryview(block)
                while view:
                    written = self.result_file.write(view)
                    if not written: raise OSError("native canonical result writer made no progress")
                    view = view[written:]
            os.fsync(self.result_file.fileno())
            if total != count or actual.hexdigest() != result_sha:
                raise ValueError("native media result changed across its exact original publication admission")
            self.result_identity = _identity(os.fstat(self.result_file.fileno()))
            if result_path.is_symlink() or _identity(result_path.lstat()) != self.result_identity or _file_hash(self.result_file) != result_sha:
                raise ValueError("native canonical media result lost its exact generated bytes")
            self.result_lease.commit(path=result_path, promised_bytes=count, retain_open_backing=True)
            self.artifact_record = validate_artifact({"format": ARTIFACT_FORMAT, "version": 1,
                "sourceActionId": self.source_action_id, "rootActionId": self.root_action_id, "intentSha256": self.intent_sha,
                "authorizationExecutionId": self.authorization.execution_id,
                "path": portable_result["path"], "bytes": self.artifact_identity[2], "sha256": result["artifactSha256"],
                "mimeType": result["mimeType"], "modality": arguments["modality"], "resultPath": result_path.relative_to(self.root.engine_path).as_posix(),
                "resultBytes": count, "resultSha256": result_sha,
                "randomness": self.permit.randomness.summary()})
            self.intent.artifact_record, self.intent._artifact_job = self.artifact_record, self
            with self.snapshot.mutation():
                for brain, identifier, turn in ((self.source, self.source_action_id, self.session.original_turn_id),
                        (self.root, self.root_action_id, self.session.root_turn_id)):
                    self.snapshot.participant(brain).require(brain)
                    row = {"id": "ultra-inherited-imagination-artifact:" + identifier,
                        "kind": "ultra-inherited-imagination-artifact", "turnId": turn,
                        "attention_epoch": brain._attention_epoch(), "artifact": self.artifact_record}
                    old = brain.conversation.payload_by_id("trace", row["id"])
                    if old is None: brain.conversation.append("trace", (row,))
                    elif old != row: raise ValueError("native artifact conflicts with its original durable outcome row")
            self.phase = "artifact-prepared"
        except BaseException as error:
            self.failure, self.phase = error, "effect-uncertain"
            error.retirement_owner = self
            raise

    def require_artifact(self):
        self.require_control()
        if (self.artifact_record is None or self.file is None or self.file.closed
                or _identity(os.fstat(self.file.fileno())) != self.artifact_identity
                or _identity((self.root.engine_path / self.artifact_record["path"]).lstat()) != self.artifact_identity):
            raise ValueError("native artifact publication lost its actual immutable file custody")
        if (self.result_file is None or self.result_file.closed
                or _identity(os.fstat(self.result_file.fileno())) != self.result_identity
                or _identity((self.root.engine_path / self.artifact_record["resultPath"]).lstat()) != self.result_identity):
            raise ValueError("native artifact publication lost its actual immutable canonical result FD")

    def root_committed(self, group, root_owner):
        self.require_artifact()
        if (self.phase not in ("artifact-prepared", "artifact-committed")
                or self.session._imagination_commit_scope != (group, root_owner) or root_owner.brain is not self.root):
            raise ValueError("native artifact has no real original child/root commit callback")
        group.require_owner(root_owner)
        if not group.is_staging(root_owner) or not root_owner._committed:
            raise ValueError("native artifact Root callback precedes actual global publication")
        parent = self.root.__dict__.get("ultra_state_manifest")
        from .ultra_connected_complete_header import _parent
        _parent(parent, self.root.brain_id)
        from .root_metadata_publication import require_complete_publication
        require_complete_publication(self.root.engine_path, parent)
        self.committed_parent = copy.deepcopy(parent)
        self.phase = "artifact-committed"  # Fate BEFORE fallible cleanup/transport.

    def file_delivery(self):
        if self.delivery is not None: return self.delivery
        self.require_artifact()
        if self.phase != "artifact-committed" or self.committed_parent is None:
            raise RuntimeError("native artifact cannot escape before its actual root commit")
        value = UltraInheritedImaginationDelivery(_KEY, self)
        # Transfer exact extant leases/FDs, never a second reserve or JSON grant.
        self.worker._native_imagination_jobs[self.key] = value
        self.session._imagination_artifact_authorities[self.root_action_id] = value
        self.file = self.lease = self.effects = None
        self.result_file = self.result_lease = None
        self.metadata_leases = []
        self.delivery = value
        return value

    def acknowledge_root_publication(self, publication, intent):
        from .ultra_inherited_imagination_publication import require_imagination_publication
        require_imagination_publication(publication, self.root, intent)
        if self.phase == "artifact-committed": return  # Fixed same original artifact fate, no writes/forward.
        if self.intent is not intent or self.phase != "artifact-prepared":
            raise ValueError("native artifact observer changed its original prepared source/effect")
        self.require_artifact()
        self.committed_parent = copy.deepcopy(publication.parent)
        self.phase = "artifact-committed"

    def retire_source(self):
        receipt = self.source_rebound
        if (self.phase != "artifact-committed" or self.delivery is None or type(receipt) is not _SourceRebound
                or receipt not in _REBINDS or receipt.job is not self or receipt.session is not self.session):
            raise RuntimeError("unfinished native artifact retains its actual source owner")
        if self.authorization is not None: self.authorization.close(); self.authorization = None
        self.worker = self.session = self.intent = self.source = self.snapshot = self.permit = self.root = None
        self.artifact_record = self.visible_action = self.generated_result = None
        _JOB_OPERANDS.pop(self, None)
        self.source_rebound = None

    def retire_deferred_source(self):
        from .ultra_inherited_imagination_deferred import is_deferred_cue
        value = self.deferred_owner
        if (not is_deferred_cue(value) or value.phase != "retained" or value.worker is not self.worker
                or value.root is not self.root or self.worker._native_imagination_jobs.get(self.key) is not value
                or not self.session._committed or self.started or self.lease is not None or self.authorization is not None):
            raise RuntimeError("deferred source cleanup has no actual committed cue/allocation handoff")
        self.worker = self.session = self.intent = self.source = self.snapshot = self.root = self.permit = None
        self.visible_action = self.generated_result = self.artifact_record = None
        _JOB_OPERANDS.pop(self, None)


class UltraInheritedImaginationDelivery:
    """Actual committed artifact data/FD custody, NO source compute permission."""
    def __init__(self, key, job=None, *, _restored_origin=None, _operation_origin=None):
        if key is not _KEY: raise TypeError("native artifact delivery requires its actual committed issuer")
        if _operation_origin is not None:
            from .ultra_inherited_imagination_deferred import require_deferred_media_operation, require_deferred_authorization_context
            from .ultra_complete_commit import require_complete_publication_disposition
            operation = require_deferred_media_operation(_operation_origin)
            if job is not None or _restored_origin is not None or operation.snapshot is not None or not operation.started:
                raise TypeError("deferred artifact cannot mix actual source issuers or precede current settlement")
            operation.require_serial(); operation.require_artifact()
            require_complete_publication_disposition(operation.artifact_receipt, operation.root_owner, global_root=True, settled=True, durable=True)
            owner = operation.owner
            if operation.artifact_receipt.outcome != "selected" or owner.authorization is None:
                raise ValueError("deferred artifact has no actual selected Root/original authorization")
            self.worker, self.root, self.record = operation.worker, operation.root, operation.artifact_record
            self.file, self.lease, self.effects = operation.file, owner.output_forecast, operation.effects
            self.result_file, self.result_lease, self.result_before = operation.result_file, operation.result_lease, operation.result_identity
            self.metadata_leases, self.before = operation.metadata_leases, operation.artifact_identity
            self.execution_id, self.turn_id = owner.execution_id, owner.turn_id
            self.source_id, self.source_turn = owner.intent_record["sourceBrainId"], owner.intent_record["sourceTurnId"]
            self.authorization_id = owner.authorization.execution_id
            self.root_action_id, self.source_action_id, self.intent_sha = owner.root_action_id, owner.source_action_id, digest(owner.intent_record)
            self.signature = self.worker._inline_signature(require_deferred_authorization_context(owner)[0][0]["arguments"])
            self.source_custody = None
        elif _restored_origin is None:
            if type(job) is not UltraInheritedImaginationJob or job not in _JOBS or job.phase != "artifact-committed" or job.committed_parent is None:
                raise TypeError("native artifact delivery requires its actual committed job")
            self.worker, self.root, self.record = job.worker, job.root, job.artifact_record
            self.file, self.lease, self.effects = job.file, job.lease, job.effects
            self.result_file, self.result_lease, self.result_before = job.result_file, job.result_lease, job.result_identity
            self.metadata_leases = job.metadata_leases
            self.before = job.artifact_identity
            self.execution_id, self.turn_id = job.session.entry["id"], job.session.root_turn_id
            self.source_id, self.source_turn = job.source.brain_id, job.session.original_turn_id
            self.authorization_id = job.authorization.execution_id
            self.root_action_id, self.source_action_id, self.intent_sha = job.root_action_id, job.source_action_id, job.intent_sha
            self.signature = job.worker._inline_signature(job.visible_action["arguments"])
            self.source_custody = None
        else:
            from .ultra_inherited_imagination_restore import require_original_artifact_restore
            origin = require_original_artifact_restore(_restored_origin)
            if job is not None: raise TypeError("native artifact cannot mix live and restored source issuers")
            self.worker, self.root, self.record = origin.worker, origin.root, origin.record
            self.file, self.lease, self.effects = origin.file, origin.lease, None
            self.result_file, self.result_lease, self.result_before = origin.result_file, None, origin.result_before
            self.metadata_leases, self.before = [], origin.before
            self.execution_id, self.turn_id = origin.session.entry["id"], origin.session.root_turn_id
            self.source_id, self.source_turn = origin.intent.record["sourceBrainId"], origin.intent.record["sourceTurnId"]
            self.authorization_id = self.record["authorizationExecutionId"]
            self.root_action_id, self.source_action_id = self.record["rootActionId"], self.record["sourceActionId"]
            self.intent_sha = digest(origin.intent.record)
            self.signature = self.worker._inline_signature(origin.session._outward(origin.intent.action)["arguments"])
            self.source_custody = origin
        self.source_path = self.root.engine_path / self.record["path"]
        self.target, self.output_file, self.output_lease, self.output_before = None, None, None, None
        from .ultra_inherited_imagination_files import native_data_operation_id
        self.receipt_read = None
        self.data_job_id = native_data_operation_id(self.root.brain_id, self.execution_id, self.root_action_id, self.authorization_id)
        self.accepted_receipt, self.phase = None, "committed"
        self.owner_nonce = uuid.uuid4().hex
        self.source_result_bytes = self.record["resultBytes"]
        self.result_sha, self.artifact_sha = self.record["resultSha256"], self.record["sha256"]
        self.receipt_ticket = None
        self.receipt_installed = False
        self.copy_mode, self.copy_offset, self.copy_attempt = None, 0, None
        self.alias_attempt, self.alias_lease = None, None
        self.output_path = self.output_dir_identity = None
        self.source_links = os.fstat(self.file.fileno()).st_nlink
        self.ready = threading.Event()
        _DELIVERIES.add(self)
        _DELIVERY_SOURCES[self] = (self.record, copy.deepcopy(self.record), self.owner_nonce,
            self.source_result_bytes, self.result_sha, self.artifact_sha, self.before, self.result_before)
        if self.effects is not None:
            self.effects.job = None  # Sealed sink can close backings, never write/generate again.

    @property
    def key(self): return self.root.brain_id, self.root_action_id

    def require_control(self):
        if (self not in _DELIVERIES or self.worker.brains.get(self.root.brain_id) is not self.root
                or self.worker._native_imagination_jobs.get(self.key) is not self):
            raise RuntimeError("native artifact data lost its actual loaded Worker/file owner")
        original = _DELIVERY_SOURCES.get(self)
        retired = _DELIVERY_RETIREMENTS.get(self)
        if retired is None:
            if (original is None or self.record is not original[0] or self.record != original[1]
                    or (self.owner_nonce, self.source_result_bytes, self.result_sha, self.artifact_sha, self.before, self.result_before) != original[2:]):
                raise ValueError("native artifact metadata lost its actual original immutable source")
        elif self.accepted_receipt != retired[1] or self.target != retired[0]:
            raise ValueError("native artifact cleanup changed its exact accepted publication ticket")
        if self.target is not None and self.target != _DELIVERY_TARGETS.get(self):
            raise ValueError("native artifact changed its originally issued delivery target")

    def require_file(self):
        self.require_control()
        if (self.phase not in ("committed", "claimed") or self.file is None or self.file.closed
                or _identity(os.fstat(self.file.fileno())) != self.before
                or self.source_path.is_symlink() or _identity(self.source_path.lstat()) != self.before):
            raise ValueError("native artifact lost its original immutable generated bytes")
        if (self.result_file is None or self.result_file.closed
                or _identity(os.fstat(self.result_file.fileno())) != self.result_before
                or _identity((self.root.engine_path / self.record["resultPath"]).lstat()) != self.result_before):
            raise ValueError("native artifact lost its original immutable canonical result file")

    def claim(self, params, job_id):
        from .ultra_state_store import _safe_ancestors
        import re
        self.require_control()
        self.require_ready()
        if self.alias_attempt is not None: self._settle_alias()
        if self.copy_attempt is not None: self._settle_copy_attempt()
        self.require_file()
        if (set(params) != {"brainId", "streamId", "neuralActionId", "jobId", "storagePath", "ownerNonce", "sourceResultSha256"}
                or params.get("brainId") != self.root.brain_id or params.get("streamId") != self.turn_id
                or params.get("neuralActionId") != self.root_action_id or params.get("jobId") != job_id
                or type(job_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id) is None
                or params.get("ownerNonce") != self.owner_nonce or params.get("sourceResultSha256") != self.record["resultSha256"]
                or Path(str(params.get("storagePath", ""))).absolute() != self.root.storage_path.absolute()):
            raise ValueError("native artifact claim changed its original selected operands/output owner")
        if self.target is None:
            directory = self.root.engine_path / "artifacts"
            if self.alias_lease is None and self.output_lease is None:
                self.alias_lease = self.root.resource_policy.reserve_spill(65536,
                    "native inherited media exact root alias metadata")
            self.require_file()
            if not directory.exists(): directory.mkdir()
            _safe_ancestors(directory)
            current_dir = directory.lstat()
            identity = (current_dir.st_dev, current_dir.st_ino)
            if self.output_dir_identity is None: self.output_dir_identity = identity
            elif self.output_dir_identity != identity: raise ValueError("native artifact output directory changed")
            self.output_path = directory / self.source_path.name
            if self.output_file is None:
                try: named = self.output_path.lstat()
                except FileNotFoundError: named = None
                if named is not None and (named.st_dev, named.st_ino) == self.before[:2]:
                    self.copy_mode, self.copy_offset = "alias", self.before[2]
                elif named is None and current_dir.st_dev == self.before[0] and self.copy_mode is None:
                    self.alias_attempt = (self.before, self.source_links, self.output_path)
                    try: os.link(self.source_path, self.output_path, follow_symlinks=False)
                    except OSError as error:
                        if self.output_path.exists(): self._settle_alias()
                        elif error.errno in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EOPNOTSUPP):
                            self.alias_attempt, self.copy_mode = None, "write"
                        else: raise
                    else: self._settle_alias()
                    if self.copy_mode != "write": self.copy_mode, self.copy_offset = "alias", self.before[2]
                else:
                    self.copy_mode = "verify" if named is not None else "write"
                if self.copy_mode == "alias":
                    self.output_file = os.fdopen(os.open(self.output_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
                    self.output_lease, self.alias_lease = self.alias_lease, None
                else:
                    if self.output_lease is None:
                        self.output_lease = self.root.resource_policy.reserve_spill(self.before[2] + 65536,
                            "native inherited media bounded portable file copy")
                    self.require_file()
                    try:
                        descriptor = os.open(self.output_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
                    except FileExistsError:
                        self.copy_mode = "verify"
                        descriptor = os.open(self.output_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                    self.output_file = os.fdopen(descriptor, "r+b" if self.copy_mode == "write" else "rb", buffering=0)
                    self.output_lease.bind_path(self.output_path)
                    if self.alias_lease is not None: self.alias_lease.release(); self.alias_lease = None
                self.output_before = _identity(os.fstat(self.output_file.fileno()))
                if not stat.S_ISREG(os.fstat(self.output_file.fileno()).st_mode): raise ValueError("native output alias/copy is not regular")
                if self.copy_mode == "verify" and self.output_before[2] != self.before[2]:
                    raise ValueError("existing content-addressed root artifact has another byte extent")
            if self.copy_offset < self.before[2]: return self._copy_pending()
            self._finish_output()
        destination = self.root.engine_path / self.target["artifactPath"]
        if (_identity(destination.lstat()) != self.output_before or self.output_file is None or self.output_file.closed
                or _identity(os.fstat(self.output_file.fileno())) != self.output_before):
            raise ValueError("native artifact retry lost its exact already-published root file")
        return {"format": "omni-ultra-inherited-imagination-file-claim", "version": 1,
            "delivery": copy.deepcopy(self.target), "sourceResultBytes": self.source_result_bytes,
            "sourceResultSha256": self.result_sha, "ownerNonce": self.owner_nonce}

    def _settle_alias(self):
        if self.alias_attempt is None: return
        old, links, destination = self.alias_attempt
        info, named = os.fstat(self.file.fileno()), self.source_path.lstat()
        target = destination.lstat()
        current = _identity(info)
        if (current[:4] != old[:4] or _identity(named) != current or info.st_nlink != links + 1
                or _identity(target) != current or not stat.S_ISREG(target.st_mode)
                or destination.is_symlink()):
            raise ValueError("native artifact own hardlink transition changed original content/identity")
        # ONLY this actual own nlink/ctime transition is rebound; original
        # content/mtime/size/dev/inode and raw expected SHA stay unchanged.
        original = _DELIVERY_SOURCES[self]
        self.before, self.source_links = current, info.st_nlink
        _DELIVERY_SOURCES[self] = (*original[:6], current, original[7])
        self.alias_attempt = None

    def _copy_pending(self):
        return {"format": "omni-ultra-inherited-imagination-copy-pending", "version": 1,
            "brainId": self.root.brain_id, "streamId": self.turn_id, "neuralActionId": self.root_action_id,
            "ownerNonce": self.owner_nonce, "sourceResultSha256": self.result_sha,
            "artifactSha256": self.artifact_sha, "artifactBytes": self.before[2],
            "copyOffset": self.copy_offset, "copyChunkBytes": 65536}

    def _require_output(self):
        self.require_file()
        info = self.output_path.parent.lstat()
        if ((info.st_dev, info.st_ino) != self.output_dir_identity or self.output_path.is_symlink()
                or self.output_file is None or self.output_file.closed
                or _identity(os.fstat(self.output_file.fileno())) != self.output_before
                or _identity(self.output_path.lstat()) != self.output_before):
            raise ValueError("native bounded artifact copy lost its exact destination FD/name")

    def _settle_copy_attempt(self):
        if self.copy_attempt is None: return
        before, offset, raw = self.copy_attempt
        current = _identity(os.fstat(self.output_file.fileno()))
        if (current[:2] != before[:2] or not before[2] <= current[2] <= offset + len(raw)
                or _identity(self.output_path.lstat()) != current):
            raise ValueError("native copy retry lost its exact original owned partial inode")
        self.output_file.seek(offset)
        actual = self.output_file.read(current[2] - offset)
        if actual != raw[:len(actual)]: raise ValueError("native partial copy differs from the original source span")
        self.output_before, self.copy_offset, self.copy_attempt = current, current[2], None

    def copy_artifact(self, params):
        self.require_control()
        self.require_ready()
        if self.copy_attempt is not None: self._settle_copy_attempt()
        self._require_output()
        fields = {"brainId", "streamId", "neuralActionId", "ownerNonce", "sourceResultSha256", "offset", "count"}
        offset, count = params.get("offset"), params.get("count")
        if (set(params) != fields or params.get("brainId") != self.root.brain_id or params.get("streamId") != self.turn_id
                or params.get("neuralActionId") != self.root_action_id or params.get("ownerNonce") != self.owner_nonce
                or params.get("sourceResultSha256") != self.result_sha or type(offset) is not int or type(count) is not int
                or not 0 < count <= 65536 or offset < 0 or offset > self.copy_offset or offset + count > self.before[2]
                or self.copy_mode not in ("write", "verify")):
            raise ValueError("native portable artifact copy changed its exact source/span")
        self.file.seek(offset); raw = self.file.read(count)
        if len(raw) != count: raise ValueError("native artifact source changed its exact bounded copy extent")
        if offset < self.copy_offset or self.copy_mode == "verify":
            self.output_file.seek(offset)
            if self.output_file.read(count) != raw: raise ValueError("native root copy does not equal its original source span")
        else:
            self.copy_attempt = (self.output_before, offset, raw)
            self.output_file.seek(offset)
            view = memoryview(raw)
            while view:
                written = self.output_file.write(view)
                if not written: raise OSError("native bounded artifact copier made no progress")
                view = view[written:]
            self.output_file.seek(offset)
            if self.output_file.read(count) != raw: raise ValueError("native written copy differs from its original source span")
            self.output_before = _identity(os.fstat(self.output_file.fileno()))
            self.copy_attempt = None
        self.copy_offset = max(self.copy_offset, offset + count)
        self._require_output()
        if self.copy_offset < self.before[2]: return self._copy_pending()
        self._finish_output()
        return {"format": "omni-ultra-inherited-imagination-file-claim", "version": 1,
            "delivery": copy.deepcopy(self.target), "sourceResultBytes": self.source_result_bytes,
            "sourceResultSha256": self.result_sha, "ownerNonce": self.owner_nonce}

    def _finish_output(self):
        self._require_output()
        if self.copy_offset != self.before[2]: raise RuntimeError("native artifact copy has not reached its actual final byte")
        if self.copy_mode == "write": os.fsync(self.output_file.fileno())
        self.output_lease.commit(path=self.output_path, promised_bytes=self.before[2], retain_open_backing=True)
        self._require_output()
        if self.target is None:
            self.target = self.observation_target()
            if self.target["artifactPath"] != self.output_path.relative_to(self.root.engine_path).as_posix():
                raise ValueError("native artifact output changed its deterministic original publication path")
            _DELIVERY_TARGETS[self] = copy.deepcopy(self.target)
            self.phase = "claimed"

    def observation_target(self):
        """Fixed correlation DATA from the actual committed file issuer.

        A cold restored inbox can match the original small observation even
        before a transport wrapper reclaims its Root output alias. This does
        NOT set ``target``/claimed state, publish a file, or grant an ACK; the
        actual source/session/execution holder remains the perception owner.
        """
        self.require_file()
        from .ultra_inherited_imagination_files import validate_delivery
        target = validate_delivery({"format": "omni-ultra-inherited-imagination-delivery", "version": 1,
            "brainId": self.root.brain_id, "inheritedExecutionId": self.execution_id, "turnId": self.turn_id,
            "rootActionId": self.root_action_id, "sourceBrainId": self.source_id, "sourceTurnId": self.source_turn,
            "sourceActionId": self.source_action_id, "intentSha256": self.intent_sha, "artifactSha256": self.artifact_sha,
            "resultSha256": self.result_sha, "authorizationExecutionId": self.authorization_id, "jobId": self.data_job_id,
            "artifactPath": "artifacts/" + self.source_path.name, "artifactBytes": self.before[2]})
        self.require_file()
        return target

    def read_result(self, params):
        self.require_ready()
        self.require_file()
        fields = {"brainId", "streamId", "neuralActionId", "ownerNonce", "sourceResultSha256", "offset", "count"}
        offset, count = params.get("offset"), params.get("count")
        if (set(params) != fields or params.get("brainId") != self.root.brain_id or params.get("streamId") != self.turn_id
                or params.get("neuralActionId") != self.root_action_id or params.get("ownerNonce") != self.owner_nonce
                or params.get("sourceResultSha256") != self.result_sha or type(offset) is not int or type(count) is not int
                or offset < 0 or not 0 < count <= 65536 or offset + count > self.source_result_bytes or self.target is None):
            raise ValueError("native canonical result read changed its actual held source/span")
        self.result_file.seek(offset)
        raw = self.result_file.read(count)
        if len(raw) != count: raise ValueError("native canonical result read changed its exact byte extent")
        self.require_file()
        return {"format": "omni-ultra-inherited-imagination-result-chunk", "version": 1,
            "brainId": self.root.brain_id, "streamId": self.turn_id, "neuralActionId": self.root_action_id,
            "ownerNonce": self.owner_nonce, "sourceResultSha256": self.result_sha,
            "offset": offset, "bytes": count, "dataBase64": base64.b64encode(raw).decode("ascii")}

    def require_ready(self):
        if not self.ready.is_set():
            from .offload import NeuralStateResourcePause
            error = NeuralStateResourcePause("native artifact awaits its actual rebound source/inbox boundary",
                {"paused": True, "recoverable": True, "nativeImaginationPending": True})
            error.retirement_owner = self
            raise error

    def publish_ready(self, session):
        if self.ready.is_set(): return
        from .ultra_connected_execution import UltraInheritedExecutionSession
        self.require_file()
        if (type(session) is not UltraInheritedExecutionSession or session.root is not self.root
                or session._call_depth != 1 or session.source_snapshot is None or session.source_snapshot.state != "retained"
                or session._imagination_artifact_authorities.get(self.root_action_id) is not self
                or threading.get_ident() != session._lifetime_thread):
            raise RuntimeError("native artifact cannot publish readiness before its exact original cursor/source rebind")
        with self.worker._steering_lock:
            active = self.worker._chat_steering.get((self.root.brain_id, session.root_turn_id))
            if active is None or active.suspension_freezing or active.observation_inbox is None:
                raise RuntimeError("native artifact has no actual unfrozen same-turn inbox owner")
            self.ready.set()

    def acknowledge(self, params):
        from .ultra_inherited_imagination_receipt import verify_native_imagination_receipt
        self.require_control()
        if self.target is None or params.get("delivery") != self.target:
            raise ValueError("native artifact receipt changed its original actual delivery target")
        receipt = (params.get("evidenceId"), params.get("evidenceSha256"))
        if self.accepted_receipt is None:
            self.require_file()
            verify_native_imagination_receipt(self, params)
            from .ultra_host_activity_state import metadata_bound
            if self.receipt_ticket is None:
                self.receipt_ticket = self.root.resource_policy.reserve_ram(metadata_bound(self.target) * 4 + 65536,
                    "native inherited artifact fixed lost-ACK retirement receipt")
            self.require_file()
            self.accepted_receipt = receipt
            _DELIVERY_RETIREMENTS[self] = (copy.deepcopy(self.target), receipt)
            self.phase = "retiring"
        elif receipt != self.accepted_receipt:
            raise ValueError("native artifact retirement cannot change its actual accepted evidence")
        # Same private fixed cleanup ticket survives any lost close/release ACK.
        if self.file is not None: self.file.close(); self.file = None
        if self.result_file is not None: self.result_file.close(); self.result_file = None
        if self.output_file is not None: self.output_file.close(); self.output_file = None
        if self.effects is not None: self.effects.close_backings(self); self.effects = None
        if self.output_lease is not None: self.output_lease.backing_closed(); self.output_lease = None
        if self.result_lease is not None: self.result_lease.backing_closed(); self.result_lease = None
        if self.source_custody is not None: self.source_custody.close(); self.source_custody = None
        self.record = None
        self.signature = ""
        _DELIVERY_SOURCES.pop(self, None)  # Release original result graph before its RAM.
        while self.metadata_leases:
            self.metadata_leases[0].release(); self.metadata_leases.pop(0)
        if self.lease is not None: self.lease.release(); self.lease = None
        self.phase = "retired"
        if not self.receipt_installed:
            key = (self.root.brain_id, self.target["jobId"], self.target["resultSha256"])
            previous = self.worker._native_imagination_retired.get(key)
            if previous is not None:
                previous.acknowledge(params)
                self.receipt_ticket.release()
            else:
                self.worker._native_imagination_retired[key] = _RetiredDelivery(_KEY, self.target, receipt, self.receipt_ticket)
            self.receipt_ticket, self.receipt_installed = None, True
        self.worker._native_imagination_jobs.pop(self.key)
        return {"format": "omni-ultra-inherited-imagination-delivery-ack", "version": 1,
            "delivery": copy.deepcopy(self.target), "retired": True}

    def arguments_match(self, value):
        return self.worker._inline_signature(value) == self.signature


class _RetiredDelivery:
    """Charged fixed ACK per EXACT target; no files/tensors/source owner."""
    def __init__(self, key, target, evidence, lease):
        if key is not _KEY or lease is None: raise TypeError("native retirement ACK requires its real completed cleanup")
        self.target, self.evidence, self.lease = copy.deepcopy(target), evidence, lease
        self.main_acknowledged = False
        self.prune_read = None
        self.prune_error = None
        _RETIRED.add(self)

    def acknowledge(self, params):
        if (self not in _RETIRED or self.lease is None or params.get("delivery") != self.target
                or (params.get("evidenceId"), params.get("evidenceSha256")) != self.evidence):
            raise ValueError("native artifact ACK retry changed its exact retired target/evidence")
        return {"format": "omni-ultra-inherited-imagination-delivery-ack", "version": 1,
            "delivery": copy.deepcopy(self.target), "retired": True}

    def close(self):
        if self.prune_read is not None: self.prune_read.close(); self.prune_read = None
        if self.lease is not None: self.lease.release(); self.lease = None


def require_inherited_imagination_delivery(value):
    if type(value) is not UltraInheritedImaginationDelivery or value not in _DELIVERIES:
        raise TypeError("native artifact result has no actual committed file delivery owner")
    return value


def restore_committed_inherited_artifacts(worker, session):
    """Real global CURRENT source issuer; restores files, never executes media."""
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .ultra_inherited_imagination_restore import original_artifact_restore
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("native artifact recovery requires the actual matched source session")
    session._require()
    for intent in session._imagination_intents.values():
        if intent.artifact_record is None: continue
        key = session.root.brain_id, intent.record["rootActionId"]
        current = worker._native_imagination_jobs.get(key)
        if current is not None:
            current = require_inherited_imagination_delivery(current)
            current.require_file()
            if current.intent_sha != digest(intent.record) or current.artifact_sha != intent.artifact_record["sha256"]:
                raise ValueError("actual retained artifact holder conflicts with the restored original source")
            session._imagination_artifact_authorities[current.root_action_id] = current
            continue
        origin = original_artifact_restore(worker, session, intent)
        value = UltraInheritedImaginationDelivery(_KEY, _restored_origin=origin)
        worker._native_imagination_jobs[key] = value
        session._imagination_artifact_authorities[value.root_action_id] = value
        origin.file = origin.result_file = origin.lease = None  # Exact FD/lease transfer after real issuance.
        session._imagination_artifact_restore_custody.remove(origin)


def native_imagination_route(worker, brain_id, action_id):
    """DATA-only routing refusal; never a file/source/effect capability.

    In particular a temporarily missing holder must not send a known native
    action into the old shadow-decoder generation path. The actual holder is
    still required by every read/claim/authorization operation.
    """
    if type(brain_id) is not str or type(action_id) is not str: return None
    root = worker.brains.get(brain_id)
    if root is None: return None
    from .ultra_connected_host import UltraConnectedBrainHost
    host = root.__dict__.get("_ultra_native_host")
    if type(host) is not UltraConnectedBrainHost or host._closed: return None
    for ticket in worker._native_imagination_retired.values():
        if (type(ticket) is _RetiredDelivery and ticket in _RETIRED
                and ticket.target["brainId"] == brain_id and ticket.target["rootActionId"] == action_id):
            return ticket.target["turnId"]
    from .ultra_connected_execution import UltraInheritedExecutionSession
    session = root.__dict__.get("_ultra_retained_inherited_execution_session")
    if type(session) is UltraInheritedExecutionSession and session.root is root and not session.closed:
        for identifier, alias in session.aliases.items():
            action = session.source_actions.get(alias.get("rootActionId"))
            if (alias.get("rootActionId") == action_id and type(action) is dict and action.get("kind") == "imagine"
                    and action.get("toolId") == "modality.imagine" and action.get("action") == "generate"):
                return session.root_turn_id
    # These already-loaded closed queue fields may only select a refusal.
    # Even a caller-supplied/foreign descriptor cannot manufacture a holder.
    queue = root.__dict__.get("connected_executions")
    if type(queue) is not dict or type(queue.get("entries")) is not list: return None
    for entry in queue["entries"]:
        proof = entry.get("ultraNativeResume") if type(entry) is dict else None
        if type(proof) is not dict or proof.get("version") != 4: continue
        intents, aliases = proof.get("imaginationIntents"), proof.get("actionAliases")
        if type(intents) is not list or type(aliases) is not list: continue
        for alias in aliases:
            if (type(alias) is dict and alias.get("rootBrainId") == brain_id and alias.get("rootActionId") == action_id
                    and alias.get("rootTurnId") == entry.get("rootTurnId")
                    and any(type(row) is dict and row.get("sourceActionId") == alias.get("sourceActionId") for row in intents)):
                return entry["rootTurnId"]
    return None


def _missing_native_owner():
    from .offload import NeuralStateResourcePause
    return NeuralStateResourcePause("the original native imagination owner is unavailable; this action must not be regenerated",
        {"paused": True, "recoverable": True, "nativeImaginationOwnerUnavailable": True})


def native_imagination_status(worker, brain_id, action_id):
    value = worker._native_imagination_jobs.get((brain_id, action_id))
    if value is None:
        turn = native_imagination_route(worker, brain_id, action_id)
        return None if turn is None else {"exists": False, "kind": "native-inherited-file", "brainId": brain_id,
            "neuralActionId": action_id, "streamId": turn, "ready": False, "started": False, "cancelled": False}
    from .ultra_inherited_imagination_deferred import is_deferred_cue
    if is_deferred_cue(value):
        value.require_control()
        operation = value.operation
        uncertain = operation is not None and (operation.phase == "family-changed" or operation.started and operation.artifact_record is None)
        authorization = value.authorization
        operation_id = None
        if authorization is not None and authorization.verified:
            from .ultra_inherited_imagination_files import native_data_operation_id
            operation_id = native_data_operation_id(brain_id, value.execution_id, value.root_action_id, authorization.execution_id)
        return {"exists": True, "kind": "native-inherited-file", "brainId": brain_id, "neuralActionId": action_id,
            "streamId": value.turn_id, "started": value.started, "ready": False, "cancelled": value.cancel_requested.is_set(),
            "continuation": "started-uncertain" if uncertain else "deferred-current-parent", "ownerNonce": value.owner_nonce,
            "intentSha256": digest(value.intent_record), "authorizationExecutionId": None if authorization is None or not authorization.verified else authorization.execution_id,
            "operationId": operation_id}
    if type(value) is UltraInheritedImaginationJob and value in _JOBS:
        value.require_control()
        return {"exists": True, "kind": "native-inherited-file", "brainId": brain_id, "neuralActionId": action_id,
            "streamId": value.session.root_turn_id, "started": value.phase not in ("opening", "reserved", "authorized"),
            "ready": False, "cancelled": value.cancel_requested.is_set()}
    value = require_inherited_imagination_delivery(value); value.require_control()
    return {"exists": True, "kind": "native-inherited-file", "brainId": brain_id, "neuralActionId": action_id,
        "streamId": value.turn_id, "started": True, "ready": value.ready.is_set() and value.phase in ("committed", "claimed"), "cancelled": False,
        "ownerNonce": value.owner_nonce, "sourceResultBytes": value.source_result_bytes,
        "sourceResultSha256": value.result_sha, "artifactSha256": value.artifact_sha, "artifactBytes": value.before[2]}


def authorize_native_imagination(worker, params):
    value = worker._native_imagination_jobs.get((params.get("brainId"), params.get("neuralActionId")))
    if value is None:
        if native_imagination_route(worker, params.get("brainId"), params.get("neuralActionId")) is not None:
            raise _missing_native_owner()
        return None
    from .ultra_inherited_imagination_deferred import is_deferred_cue
    if is_deferred_cue(value):
        value.authorize(params)
        return {"accepted": True, "started": value.started, "brainId": value.root.brain_id,
            "streamId": value.turn_id, "neuralActionId": value.root_action_id}
    if type(value) is UltraInheritedImaginationJob and value in _JOBS:
        value.require_control()
        if params.get("streamId") != value.session.root_turn_id:
            raise ValueError("native imagination authorization changed its actual source/root turn")
        value.authorize(params)
        return {"accepted": True, "started": value.phase not in ("reserved", "authorized"),
            "brainId": value.root.brain_id, "streamId": value.session.root_turn_id, "neuralActionId": value.root_action_id}
    value = require_inherited_imagination_delivery(value)
    value.require_control()
    if params.get("streamId") != value.turn_id or params.get("executionId") != value.authorization_id:
        raise ValueError("committed native artifact already belongs to its original Main execution")
    return {"accepted": True, "started": True, "brainId": value.root.brain_id,
        "streamId": value.turn_id, "neuralActionId": value.root_action_id}


def cancel_native_imagination(worker, params):
    value = worker._native_imagination_jobs.get((params.get("brainId"), params.get("neuralActionId")))
    if value is None:
        if native_imagination_route(worker, params.get("brainId"), params.get("neuralActionId")) is not None:
            raise _missing_native_owner()
        return None
    from .ultra_inherited_imagination_deferred import is_deferred_cue
    if is_deferred_cue(value):
        value.require_control()
        if params.get("streamId") != value.turn_id:
            raise ValueError("deferred media cancellation changed its actual original turn")
        value.cancel_requested.set()  # SAME real in-flight producer flag; never discard pending files/intent.
        return {"requested": True, "acknowledged": False, "reason": "original-deferred-cue-retained"}
    if type(value) is UltraInheritedImaginationJob and value in _JOBS:
        value.require_control()
        if params.get("streamId") != value.session.root_turn_id:
            raise ValueError("native media cancellation changed its original source turn")
        value.cancel_requested.set()  # Flag only. No source, intent or file is discarded.
        return {"requested": True, "acknowledged": False}
    value = require_inherited_imagination_delivery(value); value.require_control()
    if params.get("streamId") != value.turn_id:
        raise ValueError("committed native media cancellation changed its original source turn")
    return {"requested": False, "acknowledged": False, "reason": "original-artifact-already-committed"}


def claim_native_imagination(worker, params):
    value = worker._native_imagination_jobs.get((params.get("brainId"), params.get("neuralActionId")))
    from .ultra_inherited_imagination_deferred import is_deferred_cue
    if is_deferred_cue(value): value.continuation_unavailable()
    if type(value) is UltraInheritedImaginationJob and value in _JOBS:
        from .offload import NeuralStateResourcePause
        error = NeuralStateResourcePause("native imagination retains its original unresolved source/artifact operation",
            {"paused": True, "recoverable": True, "nativeImaginationPending": True})
        error.retirement_owner = value
        raise error
    value = require_inherited_imagination_delivery(value)
    return value.claim(params, params.get("jobId"))


def publish_native_imagination_files(worker, session):
    for value in session._imagination_artifact_authorities.values():
        value = require_inherited_imagination_delivery(value)
        if value.worker is not worker: raise ValueError("native artifact ready event has another actual Worker")
        value.publish_ready(session)


def settle_imagination_source_retirements(session):
    """No generic session rollback/drop may orphan an actual media owner.

    Only an already issued source-rebind cleanup receipt can settle here.
    Unstarted/failed/deferred production remains exact retained custody until
    its authentic family delegation/recovery joins; it is NOT cancellation,
    a completed outcome, or permission to replay the old generation.
    """
    from .ultra_connected_execution import UltraInheritedExecutionSession
    if (type(session) is not UltraInheritedExecutionSession or not session._closing
            or session._call_depth or threading.get_ident() != session._lifetime_thread):
        raise TypeError("native media source settlement needs its actual closing invocation")
    for identifier, value in tuple(session._imagination_source_jobs.items()):
        value = require_inherited_imagination_job(value)
        if value.session is not session or value.source_action_id != identifier:
            raise ValueError("native media source settlement changed its original job/session")
        from .ultra_inherited_imagination_deferred import is_deferred_cue
        if is_deferred_cue(value.deferred_owner) and value.deferred_owner.phase == "retained":
            value.retire_deferred_source()
            session._imagination_source_jobs.pop(identifier)
            session._imagination_checkpoint_jobs.pop(identifier, None)
            continue
        if value.source_rebound is not None:
            value.retire_source()  # Fixed cleanup only; no source/lease regrant.
            session._imagination_source_jobs.pop(identifier)
            session._imagination_checkpoint_jobs.pop(identifier, None)
            continue
        from .offload import NeuralStateResourcePause
        error = NeuralStateResourcePause("the original native imagination operation still owns its selected source/cleanup frontier",
            {"paused": True, "recoverable": True, "nativeImaginationPending": True})
        error.retirement_owner = value
        raise error
    if session._imagination_checkpoint_jobs:
        raise RuntimeError("native media checkpoint custody lost its exact original source owner")


def require_imagination_terminal_route(session, identifier, observation):
    alias = session.aliases.get(identifier)
    if alias is None: raise ValueError("native imagination consequence has no actual root alias")
    value = session._imagination_artifact_authorities.get(alias["rootActionId"])
    if value is not None:
        value = require_inherited_imagination_delivery(value); value.require_file()
        execution = value.authorization_id
    else:
        value = require_inherited_imagination_job(session._imagination_source_jobs.get(identifier))
        value.require_control()
        if value.authorization is None or not value.authorization.verified:
            raise ValueError("native imagination consequence precedes its actual Main authorization")
        execution = value.authorization.execution_id
    if observation.get("executionId") != execution:
        raise ValueError("native imagination consequence changed its actual original execution identity")


def read_native_imagination_result(worker, params):
    value = worker._native_imagination_jobs.get((params.get("brainId"), params.get("neuralActionId")))
    return require_inherited_imagination_delivery(value).read_result(params)


def copy_native_imagination_artifact(worker, params):
    value = worker._native_imagination_jobs.get((params.get("brainId"), params.get("neuralActionId")))
    return require_inherited_imagination_delivery(value).copy_artifact(params)


def acknowledge_native_imagination(worker, params):
    from .ultra_inherited_imagination_files import validate_delivery
    if set(params) != {"brainId", "storagePath", "delivery", "evidenceId", "evidenceSha256"}:
        raise ValueError("native artifact acknowledgement has another closed request schema")
    target = validate_delivery(params["delivery"])
    root = worker.brains.get(params["brainId"])
    if (root is None or target["brainId"] != params["brainId"]
            or Path(str(params["storagePath"])).absolute() != root.storage_path.absolute()):
        raise ValueError("native artifact acknowledgement has no exact already-loaded root")
    current = worker._native_imagination_jobs.get((params["brainId"], target["rootActionId"]))
    if current is not None:
        return require_inherited_imagination_delivery(current).acknowledge(params)
    key = (target["brainId"], target["jobId"], target["resultSha256"])
    retired = worker._native_imagination_retired.get(key)
    if type(retired) is _RetiredDelivery and retired in _RETIRED: return retired.acknowledge(params)
    from .ultra_inherited_imagination_receipt import historical_native_imagination_ack
    return historical_native_imagination_ack(worker, params)


def _discard_loaded_holder(worker, params, method, request_id):
    from .brain_lease import BrainOwnerLease
    if worker._active_request != (method, str(request_id)):
        raise ValueError("native discard requires its actual SAME loaded normal-serial request")
    root = worker.brains.get(params.get("brainId"))
    if root is None or Path(str(params.get("storagePath", ""))).resolve() != root.storage_path.resolve():
        raise ValueError("native discard cannot load/rebind another brain or follow a caller data owner")
    lease = worker._brain_leases.get(root.brain_id)
    if type(lease) is not BrainOwnerLease: raise ValueError("native discard has no actual exclusive brain owner")
    lease.assert_exclusive()
    return root


def prepare_native_imagination_discard(worker, params, request_id):
    if type(params) is not dict or set(params) != {"brainId", "storagePath", "streamId", "neuralActionId"}:
        raise ValueError("native discard prepare has another closed routing schema")
    root = _discard_loaded_holder(worker, params, "prepare_inherited_imagination_discard", request_id)
    value = worker._native_imagination_jobs.get((root.brain_id, params["neuralActionId"]))
    from .ultra_inherited_imagination_deferred import is_deferred_cue
    if is_deferred_cue(value):
        value.require_control()
        operation = value.operation
        if operation is None or operation.busy: raise ValueError("native discard has no exited retained current operation")
        effects, turn, action, nonce, authorization = operation.effects, value.turn_id, value.root_action_id, value.owner_nonce, value.authorization
        if authorization is None or not authorization.verified: raise ValueError("native discard has no original Main generation correlation")
        authorization_id = authorization.execution_id
    elif type(value) is UltraInheritedImaginationJob and value in _JOBS:
        value.require_control()
        effects, turn, action, nonce, authorization = value.effects, value.session.root_turn_id, value.root_action_id, value.owner_nonce, value.authorization
        if authorization is None or not authorization.verified: raise ValueError("native discard has no actual original generation authorization")
        authorization_id = authorization.execution_id
    elif type(value) is UltraInheritedImaginationDelivery and value in _DELIVERIES:
        value.require_control()
        effects, turn, action, nonce, authorization_id = value.effects, value.turn_id, value.root_action_id, value.owner_nonce, value.authorization_id
    else: raise ValueError("native discard has no actual retained original holder; DATA cannot issue one")
    if turn != params["streamId"] or effects not in _EFFECTS or effects.producer_exit is None:
        raise ValueError("native discard changed its original turn or has no genuine producer EXIT")
    prepared = effects.prepared_discard
    if prepared is None:
        prepared = _NativeMediaDiscardTarget(_STORAGE_KEY, worker, value, effects, turn, action, nonce, authorization_id)
        worker._native_imagination_discard_targets[(root.brain_id, prepared.discard_nonce)] = prepared
    if prepared not in _DISCARD_TARGETS: raise ValueError("native discard routing lost its actual prepared target")
    if prepared.result is not None: raise ValueError("this original media data already retired; no new discard approval is needed")
    prepared.request_scope = ("prepare_inherited_imagination_discard", str(request_id))
    return prepared.prepare()


def discard_native_imagination_data(worker, params, request_id):
    from .ultra_inherited_imagination_files import validate_discard_target
    if type(params) is not dict or set(params) != {"brainId", "storagePath", "target", "discardExecutionId", "discardIntentSha256"}:
        raise ValueError("native discard command has another exact five-field schema")
    root = _discard_loaded_holder(worker, params, "discard_inherited_imagination_data", request_id)
    target = validate_discard_target(params["target"])
    if target["brainId"] != root.brain_id:
        raise ValueError("native discard command changed its original reviewed Main brain")
    prepared = worker._native_imagination_discard_targets.get((root.brain_id, target["discardNonce"]))
    if type(prepared) is not _NativeMediaDiscardTarget or prepared not in _DISCARD_TARGETS:
        raise ValueError("native discard DATA has no actual privately prepared operation")
    prepared.request_scope = ("discard_inherited_imagination_data", str(request_id))
    return prepared.commit(params)


def prune_native_imagination_receipts(worker, root, *, excluding=None):
    """Finite serial metadata-only pass after real Main durable ACK proof."""
    from .ultra_inherited_imagination_receipt import main_acknowledged_native_imagination
    for key, value in tuple(worker._native_imagination_retired.items()):
        if key == excluding or key[0] != root.brain_id: continue
        if type(value) is not _RetiredDelivery or value not in _RETIRED:
            raise TypeError("native artifact retirement lost its exact privately issued receipt")
        try:
            if not value.main_acknowledged:
                if not main_acknowledged_native_imagination(root, value): continue
                value.main_acknowledged = True  # Proven fate BEFORE fallible metadata lease cleanup.
            value.prune_error = None
            value.close()
            worker._native_imagination_retired.pop(key)
        except Exception as error:
            # Unrelated A metadata-read/close uncertainty is kept on A's
            # actual charged owner. It cannot turn genuine B cleanup into a
            # permanently missing ACK or discard either original target.
            value.prune_error = error


def require_inherited_imagination_job(value):
    if type(value) is not UltraInheritedImaginationJob or value not in _JOBS:
        raise TypeError("native media work has no actual original inherited job owner")
    return value


def deferred_artifact_delivery(operation):
    """Exact extant FD/lease transfer after actual CURRENT operation settles."""
    from .ultra_inherited_imagination_deferred import require_deferred_media_operation
    operation = require_deferred_media_operation(operation)
    if operation.delivery is None:
        value = UltraInheritedImaginationDelivery(_KEY, _operation_origin=operation)
        operation.delivery = value  # Strong receiving owner BEFORE detaching producer custody.
        _DEFERRED_DELIVERY_PENDING[value] = operation
        owner = operation.owner
        request = {"brainId": owner.root.brain_id, "streamId": owner.turn_id, "neuralActionId": owner.root_action_id,
            "ownerNonce": owner.owner_nonce, "authorizationExecutionId": owner.authorization.execution_id, "intentSha256": digest(owner.intent_record)}
        _DEFERRED_CONTINUATION_ACKS[value] = (request, {"format": "omni-ultra-inherited-imagination-continuation", "version": 1,
            "state": "artifact-committed", **request})
        owner.worker._native_imagination_jobs[owner.key] = value
        owner.output_forecast = None
        operation.file = operation.result_file = operation.result_lease = operation.effects = None
        operation.metadata_leases = []
    value = require_inherited_imagination_delivery(operation.delivery)
    operation.finish_delivery_custody(value)
    _DEFERRED_DELIVERY_PENDING.pop(value, None)
    value.require_file(); value.ready.set()
    return value


def acknowledge_deferred_continuation(value, params):
    """Fixed same-owner return ACK only, not another compute/start grant."""
    value = require_inherited_imagination_delivery(value)
    value.require_control()
    issued = _DEFERRED_CONTINUATION_ACKS.get(value)
    if issued is None or any(params.get(key) != part for key, part in issued[0].items()):
        raise ValueError("native continuation retry changed its actual original completed operation")
    pending = _DEFERRED_DELIVERY_PENDING.get(value)
    if pending is not None: deferred_artifact_delivery(pending)
    value.require_ready()
    return dict(issued[1])


def reserve_inherited_imagination(worker, session, source_action, visible_action):
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .ultra_inherited_imagination import require_inherited_imagination_intent
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("native media job requires the actual retained inherited invocation")
    session._require()
    identifier = source_action.get("actionId") if type(source_action) is dict else None
    intent = require_inherited_imagination_intent(session._imagination_intents.get(identifier), session)
    intent.require_selected(intent.action)
    if digest(source_action) != intent.before_action_sha or session._outward(source_action) != visible_action:
        raise ValueError("native media reservation changed its exact source/root action mapping")
    key = session.root.brain_id, intent.record["rootActionId"]
    current = worker._native_imagination_jobs.get(key)
    if current is not None:
        if type(current) is UltraInheritedImaginationJob and current.session is session and current.intent_sha == digest(intent.record): return current
        if type(current) is UltraInheritedImaginationDelivery and current in _DELIVERIES:
            current.require_file()
            if current.intent_sha == digest(intent.record) and intent.artifact_record is not None and current.artifact_sha == intent.artifact_record["sha256"]:
                session._imagination_artifact_authorities[current.root_action_id] = current
                return current
        raise RuntimeError("another actual native imagination job retains this exact artifact identity")
    job = UltraInheritedImaginationJob(_KEY, worker, session, intent, visible_action)
    worker._native_imagination_jobs[key] = job  # BEFORE first resource callback.
    session._imagination_source_jobs[job.source_action_id] = job
    try: job.prepare()
    except BaseException as error: error.retirement_owner = job; raise
    return job


__all__ = ["UltraInheritedImaginationJob", "require_inherited_imagination_job", "reserve_inherited_imagination"]
