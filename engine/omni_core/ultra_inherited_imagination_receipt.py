"""Actual Main artifact/evidence publication proof for native file retirement.

This verifies real readonly SQLite plus exact no-follow body/job files. RPC
metadata alone never acknowledges a Worker artifact or permits computation.
The same actual delivery retains every read/lease until cleanup ACK settles.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import weakref

from .ultra_inherited_imagination_files import validate_delivery
_KEY, _HISTORICAL = object(), weakref.WeakSet()
_LEARNING_DATA = weakref.WeakSet()


def _sha(raw): return hashlib.sha256(raw).hexdigest()
def _identity(value): return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _utf8_sha(value):
    if type(value) is not str: return None
    checksum = hashlib.sha256()
    for offset in range(0, len(value), 4096): checksum.update(value[offset:offset + 4096].encode("utf-8"))
    return checksum.hexdigest()


class _PublicationRead:
    def __init__(self, delivery, *, learning_owner=None):
        self.delivery, self.files, self.leases, self.database = delivery, [], [], None
        if learning_owner is not None:
            from .ultra_inherited_imagination_observation import _InheritedArtifactLearning, _LEARNERS
            if (type(learning_owner) is not _InheritedArtifactLearning or learning_owner not in _LEARNERS
                    or learning_owner.root is not delivery.root):
                raise TypeError("artifact evidence read has no actual original consequence owner")
        self.learning_owner = learning_owner
        if learning_owner is not None:
            self.read_ordinal = learning_owner.read_ordinal
            learning_owner.read_ordinal += 1
        self.closed, self.verified = False, False
        self.raw_shas = {}

    def reserve(self, byte_count, purpose):
        if self.learning_owner is not None:
            self.learning_owner.reserve_metadata("file-proof-" + str(self.read_ordinal) + "-" + str(len(self.leases)), byte_count)
            self.leases.append(None)  # Exact lower custody belongs to the retained original learner.
        else:
            self.leases.append(self.delivery.root.resource_policy.reserve_ram(byte_count, purpose))

    def read_json(self, path, expected_sha=None):
        from .ultra_state_store import _safe_ancestors
        _safe_ancestors(path.parent)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
            raise ValueError("native artifact acknowledgement cannot follow a publication file link")
        handle = os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        row = (path, handle, _identity(before)); self.files.append(row)
        self.require_files()
        self.reserve(before.st_size * 24 + 65536, "native inherited media actual host publication metadata")
        self.require_files(); self.delivery.require_file()
        raw = handle.read(before.st_size + 1)
        if len(raw) != before.st_size or expected_sha is not None and _sha(raw) != expected_sha:
            raise ValueError("native artifact acknowledgement body changed its exact publication bytes")
        value = json.loads(raw)
        self.raw_shas[str(path)] = _sha(raw)
        if type(value) is not dict: raise ValueError("native artifact publication is not a closed JSON record")
        self.require_files()
        return value

    def require_files(self):
        for path, handle, before in self.files:
            if (handle.closed or path.is_symlink() or _identity(path.lstat()) != before
                    or _identity(os.fstat(handle.fileno())) != before):
                raise ValueError("native artifact publication changed across its actual file read/admission")

    def artifact_index(self, target):
        from .ultra_state_store import _safe_ancestors
        path = self.delivery.root.engine_path / "artifacts" / "index.sqlite3"
        _safe_ancestors(path.parent)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
            raise ValueError("native artifact acknowledgement has no actual regular Main index")
        handle = os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.files.append((path, handle, _identity(before)))
        self.reserve(1024 * 1024, "native inherited media bounded actual host artifact SQLite reader")
        self.require_files(); self.delivery.require_file()
        self.database = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        self.database.execute("PRAGMA query_only=ON")
        self.database.execute("PRAGMA cache_size=-512")
        self.database.execute("BEGIN")
        self.require_files()
        meta = dict(self.database.execute("SELECT key,value FROM meta"))
        if (meta.get("format") != "omni-generated-artifact-ledger" or meta.get("formatVersion") != "1"
                or meta.get("brainId") != target["brainId"]):
            raise ValueError("native artifact acknowledgement index belongs to another actual brain")
        artifact_id = _sha((target["brainId"] + ":" + target["jobId"]).encode())
        size = self.database.execute("SELECT length(CAST(payload_json AS BLOB)) FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone()
        if size is None or type(size[0]) is not int or size[0] < 1:
            raise ValueError("native artifact has no actual durably indexed host publication")
        self.reserve(size[0] * 24 + 65536, "native inherited media exact host artifact row")
        self.require_files(); self.delivery.require_file()
        row = self.database.execute("SELECT sequence,artifact_id,payload_json,payload_sha256,previous_sha256,row_sha256 FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone()
        if row is None or len(row[2].encode()) != size[0] or _sha(row[2].encode()) != row[3]:
            raise ValueError("native artifact Main index row changed its raw payload")
        head, expected = int(meta["headSequence"]), meta["headSha256"]
        if not 1 <= row[0] <= head or int(meta["totalArtifacts"]) != head:
            raise ValueError("native artifact Main index has another committed row frontier")
        # Scalar suffix only: no unbounded rich row list/cache. The exact
        # current Main head authenticates the selected row's membership.
        cursor = self.database.execute("SELECT sequence,artifact_id,payload_sha256,previous_sha256,row_sha256 FROM artifacts WHERE sequence>=? ORDER BY sequence DESC", (row[0],))
        for sequence, identifier, payload_sha, previous, row_sha in cursor:
            raw = json.dumps({"sequence": sequence, "artifactId": identifier, "payloadSha256": payload_sha,
                "previousSha256": previous}, separators=(",", ":"), ensure_ascii=False).encode()
            if sequence != head or row_sha != expected or _sha(raw) != row_sha:
                raise ValueError("native artifact actual Main index hash chain failed")
            head, expected = head - 1, previous
        if head != row[0] - 1:
            raise ValueError("native artifact selected row is missing from the actual Main hash chain")
        value = json.loads(row[2])
        if (type(value) is not dict or value.get("id") != artifact_id or value.get("sha256") != target["artifactSha256"]
                or value.get("bytes") != target["artifactBytes"] or value.get("relativePath") != target["artifactPath"]):
            raise ValueError("native artifact actual Main index names different generated bytes")
        self.require_files()

    def close(self):
        if self.closed: return
        if self.database is not None: self.database.close(); self.database = None
        while self.files:
            self.files[0][1].close(); self.files.pop(0)
        while self.leases:
            if self.leases[0] is not None: self.leases[0].release()
            self.leases.pop(0)
        if self.learning_owner is not None: self.learning_owner.retire_metadata_read(self.read_ordinal)
        self.closed = True


def _verify_publication(delivery, params, *, learning_owner=None):
    target = validate_delivery(params.get("delivery"))
    if target != delivery.target: raise ValueError("native artifact receipt has another actual delivery owner")
    expected_id = _sha((target["brainId"] + "\0" + target["authorizationExecutionId"] + "\0completed-action-result-v1").encode())
    if params.get("evidenceId") != expected_id:
        raise ValueError("native artifact receipt has another original Main execution/evidence identity")
    if delivery.receipt_read is not None:
        delivery.receipt_read.close(); delivery.receipt_read = None
    reader = _PublicationRead(delivery, learning_owner=learning_owner)
    delivery.receipt_read = reader  # BEFORE any FD/admission can fail.
    root = delivery.root.engine_path / "action-result-learning"
    job = reader.read_json(root / "jobs" / (expected_id + ".json"))
    if (job.get("format") != "omni-action-result-learning-job-v1" or job.get("brainId") != target["brainId"]
            or job.get("evidenceId") != expected_id or job.get("executionId") != target["authorizationExecutionId"]
            or job.get("evidenceSha256") != params.get("evidenceSha256")):
        raise ValueError("native artifact receipt is not the actual retained Main evidence job")
    body = reader.read_json(root / "evidence" / (expected_id + ".jsonl"), job["evidenceSha256"])
    output = body.get("output")
    if (body.get("format") != "omni-completed-action-result-v1" or body.get("originBrainId") != target["brainId"]
            or body.get("executionId") != target["authorizationExecutionId"] or body.get("evidenceId") != expected_id
            or body.get("neuralActionId") != target["rootActionId"] or body.get("chatTurnId") != target["turnId"]
            or body.get("toolId") != "modality.imagine" or body.get("action") != "generate"
            or body.get("executionState") not in ("complete", "failed")
            or body.get("executionState") == "failed" and body.get("dispatchStarted") is not True
            or body.get("outputPresent") is not True or type(output) is not dict
            or output.get("nativeDelivery") != target or _utf8_sha(output.get("nativeResultJson")) != delivery.result_sha
            or not delivery.arguments_match(body.get("arguments", {}))):
        raise ValueError("native artifact evidence is not its actual original terminal source/execution/result")
    from .ultra_inherited_imagination_files import native_tool_claim_id
    intent_path = delivery.root.engine_path / "operational-tool-intents" / (target["authorizationExecutionId"] + ".json")
    intent = reader.read_json(intent_path)
    binding = intent.get("nativeEffect")
    if (intent.get("format") != "omni-authorized-tool-intent" or intent.get("formatVersion") != 1
            or intent.get("state") != "authorized-before-side-effects" or intent.get("id") != target["authorizationExecutionId"]
            or intent.get("brainId") != target["brainId"] or intent.get("toolId") != "modality.imagine" or intent.get("action") != "generate"
            or intent.get("permission") not in ("ask", "auto", "full") or intent.get("chatTurnId") != target["turnId"]
            or intent.get("neuralActionId") != target["rootActionId"] or type(binding) is not dict
            or binding.get("format") != "omni-main-native-tool-intent" or binding.get("version") != 1
            or binding.get("brainId") != target["brainId"] or binding.get("chatTurnId") != target["turnId"]
            or binding.get("nativeActionId") != target["rootActionId"] or binding.get("actionEventId") != body.get("actionEventId")):
        raise ValueError("native artifact ACK lost its actual original pre-effect Main authorization")
    claim_id = native_tool_claim_id(target["brainId"], target["turnId"], target["rootActionId"])
    claim = reader.read_json(intent_path.parent / (claim_id + ".json"))
    claim_data = claim.get("nativeClaim")
    if (claim.get("id") != claim_id or claim.get("brainId") != target["brainId"] or claim.get("nativeEffect") != binding
            or type(claim_data) is not dict or claim_data.get("format") != "omni-main-native-tool-intent-claim"
            or claim_data.get("version") != 1 or claim_data.get("executionId") != target["authorizationExecutionId"]
            or claim_data.get("intentSha256") != reader.raw_shas[str(intent_path)]):
        raise ValueError("native artifact ACK lost its actual original pre-effect native claim")
    reader.artifact_index(target)
    from .ultra_inherited_imagination_job import _file_hash
    if (_file_hash(delivery.file) != target["artifactSha256"]
            or _file_hash(delivery.output_file) != target["artifactSha256"]
            or _file_hash(delivery.result_file) != target["resultSha256"]):
        raise ValueError("native artifact receipt differs from the actual immutable generated/published file bytes")
    delivery.require_file(); reader.require_files()
    reader.verified = True
    # ACK authority is not released until the real read/lease cleanup ACK.
    reader.close(); delivery.receipt_read = None


def verify_native_imagination_receipt(delivery, params):
    from .ultra_inherited_imagination_job import require_inherited_imagination_delivery
    return _verify_publication(require_inherited_imagination_delivery(delivery), params)


def _same_json(left, right):
    if type(left) in (int, float) and type(right) in (int, float): return left == right
    if type(left) is not type(right): return False
    if type(left) is dict: return set(left) == set(right) and all(_same_json(left[key], right[key]) for key in left)
    if type(left) is list: return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def _effect_arguments(value):
    if type(value) is not dict: raise ValueError("historical artifact arguments are not original inert data")
    # Same routing-only exclusions as native_action_protocol. Main changes
    # current routing addresses, never semantic media settings/cue authors.
    omitted = {"assemblyIds", "conceptIds", "assemblyIdView", "conceptIdView", "sourceTurnId", "organic",
        "handledInTurn", "completedInTurn", "ponderTrace", "ponderSelfReport", "_ponderSelfReportCandidate",
        "selectionPhase", "selectionStep", "neuralActionId", "chatTurnId"}
    return {key: item for key, item in value.items() if key not in omitted}


class _HistoricalPublication:
    """Cleanup DATA proof only; NEVER retires old-process/current live leases."""
    def __init__(self, key, worker, root, target, *, learning_owner=None):
        if key is not _KEY: raise TypeError("historical artifact ACK needs its actual committed Root issuer")
        self.worker, self.root, self.target = worker, root, target
        self.root_source = self.file = self.output_file = self.result_file = self.receipt_read = None
        self.record, self.expected_arguments, self.before = None, None, []
        self.leases, self.result_sha = [], target["resultSha256"]
        self.proof_verified = False
        self.learning_owner = learning_owner
        _HISTORICAL.add(self)

    def prepare(self):
        from .brain_lease import BrainOwnerLease
        from .ultra_connected_host import UltraConnectedBrainHost
        from .ultra_private_parent import _open_immutable_parent_source
        from .connected_execution import validated_connected_executions
        from .ultra_inherited_imagination_files import native_data_operation_id, digest, validate_intent
        lease = self.worker._brain_leases.get(self.root.brain_id)
        if (type(lease) is not BrainOwnerLease or lease.storage_path != self.root.storage_path
                or type(self.root.__dict__.get("_ultra_native_host")) is not UltraConnectedBrainHost):
            raise ValueError("historical artifact ACK has no actual exclusive loaded native Root owner")
        lease.assert_exclusive()
        self.root_source = _open_immutable_parent_source(self.root.engine_path, "artifact-ack-" + self.target["rootActionId"],
            policy=self.root.resource_policy)
        entries = validated_connected_executions(self.root_source.metadata.get("connected_executions"))["entries"]
        entry = next((row for row in entries if row["id"] == self.target["inheritedExecutionId"]), None)
        proof = None if entry is None else entry.get("ultraNativeResume")
        pointer = next((row for row in proof["imaginationIntents"] if row["sourceActionId"] == self.target["sourceActionId"]), None) if proof is not None and proof["version"] >= 4 else None
        artifact = None if pointer is None else pointer["artifact"]
        if (artifact is None or entry["rootTurnId"] != self.target["turnId"] or entry["parentId"] != self.target["sourceBrainId"]
                or entry["originalTurnId"] != self.target["sourceTurnId"] or artifact["rootActionId"] != self.target["rootActionId"]
                or pointer["intentSha256"] != self.target["intentSha256"] or artifact["intentSha256"] != self.target["intentSha256"]
                or artifact["authorizationExecutionId"] != self.target["authorizationExecutionId"]
                or artifact["sha256"] != self.target["artifactSha256"] or artifact["resultSha256"] != self.target["resultSha256"]
                or artifact["bytes"] != self.target["artifactBytes"]
                or native_data_operation_id(self.root_source.parent_id, entry["id"], artifact["rootActionId"], artifact["authorizationExecutionId"]) != self.target["jobId"]):
            raise ValueError("historical artifact ACK is not its exact durable original Root/source operation")
        self.record = artifact
        reference = pointer["rootRef"]
        name = reference["sourceRef"][len("trace:"):]
        if self.root.conversation.entry_reference("trace", name) != reference:
            raise ValueError("historical artifact ACK lost its original Root intent source")
        size = self.root.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?", (reference["sourceRef"],)).fetchone()
        if size is None: raise ValueError("historical artifact intent has no actual raw extent")
        if self.learning_owner is None:
            self.leases.append(self.root.resource_policy.reserve_ram(size[0] * 24 + 262144,
                "historical native artifact exact original intent metadata"))
        else:
            self.learning_owner.reserve_metadata("original-intent", size[0] * 24 + 262144)
        if self.root.conversation.entry_reference("trace", name) != reference: raise ValueError("historical intent changed during admission")
        row = self.root.conversation.payload_by_id("trace", name)
        intent = validate_intent(None if row is None else row.get("intent"))
        if digest(intent) != pointer["intentSha256"]: raise ValueError("historical artifact intent changed original data")
        self.expected_arguments = _effect_arguments(intent["arguments"])
        from .ultra_state_store import _safe_ancestors
        for attribute, relative, count in (("file", artifact["path"], artifact["bytes"]),
                ("result_file", artifact["resultPath"], artifact["resultBytes"]),
                ("output_file", self.target["artifactPath"], self.target["artifactBytes"])):
            path = self.root.engine_path / relative; _safe_ancestors(path.parent)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_size != count:
                raise ValueError("historical artifact ACK has no exact actual retained/published bytes")
            handle = os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
            setattr(self, attribute, handle); self.before.append((path, handle, _identity(info)))
        self.require_file()

    def require_file(self):
        if self not in _HISTORICAL or self.worker.brains.get(self.root.brain_id) is not self.root:
            raise ValueError("historical artifact cleanup lost its actual loaded Root")
        if (self.root.brain_id, self.target["rootActionId"]) in self.worker._native_imagination_jobs:
            raise ValueError("a current live artifact holder must settle its own real lease fate first")
        self.worker._brain_leases[self.root.brain_id].assert_exclusive()
        for path, handle, before in self.before:
            if handle.closed or path.is_symlink() or _identity(path.lstat()) != before or _identity(os.fstat(handle.fileno())) != before:
                raise ValueError("historical artifact cleanup changed actual source file identity")

    def arguments_match(self, value):
        return _same_json(_effect_arguments(value), self.expected_arguments)

    def close(self):
        if self.receipt_read is not None: self.receipt_read.close(); self.receipt_read = None
        for attribute in ("file", "result_file", "output_file"):
            handle = getattr(self, attribute)
            if handle is not None: handle.close(); setattr(self, attribute, None)
        self.before.clear(); self.expected_arguments = None
        if self.root_source is not None: self.root_source.close(); self.root_source = None
        while self.leases:
            self.leases[0].release(); self.leases.pop(0)


def historical_native_imagination_ack(worker, params):
    target = validate_delivery(params["delivery"])
    root = worker.brains.get(params["brainId"])
    if root is None or root.brain_id != target["brainId"] or Path(params["storagePath"]).absolute() != root.storage_path:
        raise ValueError("historical native artifact ACK requires its actual already-loaded original Root")
    key = (target["brainId"], target["jobId"], target["resultSha256"])
    value = worker._native_imagination_ack_reads.get(key)
    if value is None:
        value = _HistoricalPublication(_KEY, worker, root, target)
        worker._native_imagination_ack_reads[key] = value  # BEFORE any FD/admission.
        value.prepare()
    else:
        # Failed reads/cleanup retain their exact owner; never overwrite it
        # with a new header/parent baseline or a serialized fake receipt.
        if value.target != target: raise ValueError("historical ACK retry changed its exact original target")
        proven = value.proof_verified or value.receipt_read is not None and value.receipt_read.verified
        value.close(); worker._native_imagination_ack_reads.pop(key)
        if proven:
            return {"format": "omni-ultra-inherited-imagination-delivery-ack", "version": 1, "delivery": target, "retired": True}
        return historical_native_imagination_ack(worker, params)
    _verify_publication(value, params)
    value.proof_verified = True
    value.require_file(); value.close()
    worker._native_imagination_ack_reads.pop(key)
    return {"format": "omni-ultra-inherited-imagination-delivery-ack", "version": 1, "delivery": target, "retired": True}


class _ArtifactLearningPublication:
    """Actual committed artifact/evidence DATA, never learning permission.

    A separate genuine selected participant and CURRENT Root learner own all
    mutation rights. This only borrows a live file actor or retains the
    existing immutable committed-file proof after its delivery actor retired.
    """
    def __init__(self, key, worker, root, selection, target, evidence_id, evidence_sha, learning_owner):
        from .ultra_inherited_binding import require_ultra_selected_participant
        if key is not _KEY: raise TypeError("artifact learning DATA requires its actual retained issuer")
        self.selection = require_ultra_selected_participant(root, selection)
        self.worker, self.root, self.target = worker, root, validate_delivery(target)
        self.evidence_id, self.evidence_sha = evidence_id, evidence_sha
        self.learning_owner = learning_owner
        self.data, self.owned, self.verified, self.closed = None, False, False, False
        data = self.selection.data
        if (data["rootBrainId"] != target["brainId"] or data["rootExecutionId"] != target["inheritedExecutionId"]
                or data["rootActionId"] != target["rootActionId"] or data["sourceBrainId"] != target["sourceBrainId"]
                or data["sourceActionId"] != target["sourceActionId"] or data["sourceTurnId"] != target["sourceTurnId"]
                or data["intentSha256"] != target["intentSha256"]):
            raise ValueError("artifact learning DATA changed its genuine original participant/execution")
        _LEARNING_DATA.add(self)

    def prepare(self):
        from .ultra_inherited_imagination_job import require_inherited_imagination_delivery
        if self.closed: raise ValueError("artifact learning DATA cannot reopen its retired file custody")
        params = {"brainId": self.root.brain_id, "storagePath": str(self.root.storage_path), "delivery": self.target,
            "evidenceId": self.evidence_id, "evidenceSha256": self.evidence_sha}
        if self.data is None:
            actual = self.worker._native_imagination_jobs.get((self.root.brain_id, self.target["rootActionId"]))
            if actual is not None:
                actual = require_inherited_imagination_delivery(actual)
                if actual.observation_target() != self.target: raise ValueError("artifact learning borrowed another actual file delivery")
                self.data = actual
            else:
                self.data = _HistoricalPublication(_KEY, self.worker, self.root, self.target, learning_owner=self.learning_owner)
                self.owned = True  # BEFORE actual Root/file admission. No old-process lease is adopted.
                self.data.prepare()
        _verify_publication(self.data, params, learning_owner=self.learning_owner)  # Actual index/body/authorization DATA.
        self.verified = True
        self.require()

    @property
    def path(self):
        self.require()
        return self.root.engine_path / self.data.record["path"]

    @property
    def record(self):
        self.require(); return self.data.record

    def require(self):
        from .ultra_inherited_binding import require_ultra_selected_participant
        if self not in _LEARNING_DATA or self.closed or not self.verified or self.data is None:
            raise ValueError("artifact learning DATA has no actual verified committed file custody")
        require_ultra_selected_participant(self.root, self.selection)
        self.data.require_file()
        return self

    def close(self):
        if self.closed: return
        if self.owned and self.data is not None: self.data.close()
        self.data = self.selection = self.worker = self.root = self.learning_owner = None
        self.closed = True


def prepare_artifact_learning_publication(worker, root, selection, target, evidence_id, evidence_sha, *, retain, learning_owner):
    """Original receiver must retain this exact DATA owner before callbacks."""
    from .ultra_inherited_imagination_observation import _InheritedArtifactLearning, _LEARNERS
    if (type(learning_owner) is not _InheritedArtifactLearning or learning_owner not in _LEARNERS
            or learning_owner.worker is not worker or learning_owner.root is not root or learning_owner.selection is not selection):
        raise TypeError("artifact consequence DATA requires the actual same original learning request")
    value = _ArtifactLearningPublication(_KEY, worker, root, selection, target, evidence_id, evidence_sha, learning_owner)
    retain(value)
    value.prepare()
    return value


def verify_original_imagination_failure(owner, body, reader):
    """Real terminal failure DATA, not a generation or success receipt."""
    from .ultra_inherited_imagination_observation import _InheritedArtifactLearning, _LEARNERS
    from .ultra_inherited_imagination_files import native_tool_claim_id
    if type(owner) is not _InheritedArtifactLearning or owner not in _LEARNERS or owner.reader is not reader:
        raise TypeError("native failure feedback needs its actual original serial learner")
    proof = _PublicationRead(owner, learning_owner=owner)
    owner.failure_reader = proof  # BEFORE any original Main journal/job read/admission.
    data, root = owner.selection.data, owner.root
    execution = owner.params["executionId"]
    expected_id = _sha((root.brain_id + "\0" + execution + "\0completed-action-result-v1").encode())
    if (owner.params["evidenceId"] != expected_id or body.get("executionState") != "failed" or body.get("dispatchStarted") is not True
            or body.get("originBrainId") != root.brain_id or body.get("neuralActionId") != data["rootActionId"]
            or body.get("chatTurnId") != data["rootTurnId"]
            or not _same_json(_effect_arguments(body.get("arguments")), _effect_arguments(owner.intent["arguments"]))):
        raise ValueError("failed native outcome has another actual original selected effect")
    job = proof.read_json(root.engine_path / "action-result-learning" / "jobs" / (expected_id + ".json"))
    if (job.get("format") != "omni-action-result-learning-job-v1" or job.get("brainId") != root.brain_id
            or job.get("evidenceId") != expected_id or job.get("executionId") != execution
            or job.get("evidenceSha256") != owner.params["evidenceSha256"]):
        raise ValueError("failed native outcome lost its real Main evidence job/body seal")
    path = root.engine_path / "operational-tool-intents" / (execution + ".json")
    authorization = proof.read_json(path)
    binding = authorization.get("nativeEffect")
    if (authorization.get("format") != "omni-authorized-tool-intent" or authorization.get("formatVersion") != 1
            or authorization.get("state") != "authorized-before-side-effects" or authorization.get("id") != execution
            or authorization.get("brainId") != root.brain_id or authorization.get("toolId") != "modality.imagine"
            or authorization.get("action") != "generate" or authorization.get("permission") not in ("ask", "auto", "full")
            or authorization.get("chatTurnId") != data["rootTurnId"] or authorization.get("neuralActionId") != data["rootActionId"]
            or type(binding) is not dict or binding.get("format") != "omni-main-native-tool-intent" or binding.get("version") != 1
            or binding.get("brainId") != root.brain_id or binding.get("chatTurnId") != data["rootTurnId"]
            or binding.get("nativeActionId") != data["rootActionId"] or binding.get("actionEventId") != body.get("actionEventId")):
        raise ValueError("failed native outcome lost its actual original pre-effect Main authorization")
    claim_id = native_tool_claim_id(root.brain_id, data["rootTurnId"], data["rootActionId"])
    claim = proof.read_json(path.parent / (claim_id + ".json"))
    expected = {**authorization, "id": claim_id, "nativeClaim": {"format": "omni-main-native-tool-intent-claim", "version": 1,
        "executionId": execution, "intentSha256": proof.raw_shas[str(path)]}}
    if not _same_json(claim, expected): raise ValueError("failed native outcome lost its exact original Main claim/raw intent")
    reader.require_files(); proof.require_files(); owner.require_file()
    proof.close(); owner.failure_reader = None


class _RetirementAckRead:
    """Small real Main job + immutable body hash, no live/source lease fate."""
    def __init__(self, root, target, evidence):
        self.root, self.target, self.evidence = root, target, evidence
        self.files, self.leases, self.closed = [], [], False
        self.proven = False

    def verify(self):
        from .ultra_state_store import _safe_ancestors
        base = self.root.engine_path / "action-result-learning"
        job_path = base / "jobs" / (self.evidence[0] + ".json")
        _safe_ancestors(job_path.parent)
        before = job_path.lstat()
        if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode): return False
        handle = os.fdopen(os.open(job_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.files.append((job_path, handle, _identity(before)))
        self.leases.append(self.root.resource_policy.reserve_ram(before.st_size * 24 + 131072,
            "native artifact exact Main fixed-ticket acknowledgement metadata"))
        self.require()
        raw = handle.read(before.st_size + 1)
        if len(raw) != before.st_size: raise ValueError("Main fixed-ticket job changed its admitted extent")
        job = json.loads(raw)
        if type(job) is not dict: return False
        obligation = job.get("nativeImagination") if type(job) is dict else None
        if (job.get("format") != "omni-action-result-learning-job-v1" or job.get("brainId") != self.target["brainId"]
                or job.get("evidenceId") != self.evidence[0] or job.get("evidenceSha256") != self.evidence[1]
                or type(obligation) is not dict or obligation.get("format") != "omni-main-native-imagination-publication"
                or obligation.get("version") != 1 or obligation.get("state") != "retired" or obligation.get("delivery") != self.target):
            return False
        body = base / "evidence" / (self.evidence[0] + ".jsonl")
        _safe_ancestors(body.parent); info = body.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode): return False
        stream = os.fdopen(os.open(body, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.files.append((body, stream, _identity(info)))
        self.require()
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(65536), b""): checksum.update(block)
        self.require()
        self.proven = checksum.hexdigest() == self.evidence[1]
        return self.proven

    def require(self):
        for path, handle, before in self.files:
            if handle.closed or path.is_symlink() or _identity(os.fstat(handle.fileno())) != before or _identity(path.lstat()) != before:
                raise ValueError("Main fixed-ticket ACK source changed during bounded verification")

    def close(self):
        if self.closed: return
        while self.files:
            self.files[0][1].close(); self.files.pop(0)
        while self.leases:
            self.leases[0].release(); self.leases.pop(0)
        self.closed = True


def main_acknowledged_native_imagination(root, ticket):
    if ticket.prune_read is not None:
        reader = ticket.prune_read
        reader.close(); ticket.prune_read = None
        if reader.proven: return True  # Fixed known proof; no source/stat reread after lost close ACK.
    reader = _RetirementAckRead(root, ticket.target, ticket.evidence)
    ticket.prune_read = reader
    try: result = reader.verify()
    except FileNotFoundError: result = False
    reader.close(); ticket.prune_read = None
    return result


__all__ = ["verify_native_imagination_receipt", "historical_native_imagination_ack", "main_acknowledged_native_imagination"]
