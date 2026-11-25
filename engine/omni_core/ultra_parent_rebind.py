"""Stage a complete native parent under another runtime identity, no model.

All writes belong to one exclusively created private directory. Native learned
child pointers, contact IDs and source authorship stay unchanged. Only explicit
runtime owners are rebound; failed attempts retain their nonauthoritative bytes
and retryable resource custody. The caller publishes this stage transactionally.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import sqlite3
import threading
import uuid

from .ultra_complete_state import (FORMAT as COMPLETE_FORMAT, VERSION as COMPLETE_VERSION,
    validate_parent, component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT)
from .ultra_host_activity_state import canonical, metadata_bound
from .ultra_host_resources import UltraHostResources
from .ultra_identity_rebind import append_rebind, _id
from .ultra_native_identity import validate_native_identity
from .ultra_native_rollback import _stream_paged_leaves
from .ultra_state_store import UltraStateStore, StatePointer, _safe_ancestors, _regular, _json


FORMAT = "omni-ultra-complete-rebind-result"
_MAX = (1 << 53) - 1
_RETIREMENTS, _RETIREMENT_LOCK = {}, threading.RLock()


def retry_stage_retirements():
    """One finite cleanup pass; no hidden polling or deletion of evidence."""
    with _RETIREMENT_LOCK:
        for name, owner in tuple(_RETIREMENTS.items()):
            try: owner.close()
            except BaseException as error:
                error.ultra_failed_stage_path = name
                raise
            _RETIREMENTS.pop(name)


def _close_stage(stage):
    try: stage.close()
    except BaseException as error:
        with _RETIREMENT_LOCK: _RETIREMENTS[str(stage.destination)] = stage
        error.retirement_owner = stage
        error.ultra_failed_stage_path = str(stage.destination)
        raise


def _digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def _file(path, *, expected=None):
    path = Path(path)
    _safe_ancestors(path.parent)
    before = path.lstat(); _regular(before)
    descriptor, digest = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), hashlib.sha256()
    identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    try:
        if identity(os.fstat(descriptor)) != identity(before): raise ValueError("Ultra source changed before opening")
        while True:
            block = os.read(descriptor, 65536)
            if not block: break
            digest.update(block)
        if identity(os.fstat(descriptor)) != identity(before) or identity(path.lstat()) != identity(before):
            raise ValueError("Ultra source changed during bounded verification")
    finally: os.close(descriptor)
    if expected is not None and digest.hexdigest() != expected:
        raise ValueError("Ultra source bytes differ from their exact immutable seal")
    return identity(before), digest.hexdigest()


class _Stage:
    def __init__(self, source, destination, policy):
        self.source, self.destination, self.resources = source, destination, UltraHostResources(policy)
        self.sources, self.files, self._retired, self._stores = {}, {}, [], []
        self._catalog_high_water = 0
        self._source_scopes, self._source_guards = ExitStack(), []
        self._scratch = self.resources.hooks().acquire(1024 * 1024, "Ultra native identity stage bounded transfer")

    def retain(self, value, method="release"):
        if value is not None: self._retired.append((value, method))

    def admit_catalog(self, byte_count, purpose):
        """Keep the catalog reader's high-water escrow in this stage's custody.

        Catalog ``admit`` is an acknowledgement callback, not a context-manager
        consumer. Returning a temporary RAM lease would orphan its quota token.
        Streamed shards reuse one conservative high-water reservation, which is
        retired with the stage, including retryable release failures.
        """
        if type(byte_count) is not int or not 0 <= byte_count <= _MAX:
            raise ValueError("Ultra staged catalog admission amount is invalid")
        if byte_count > self._catalog_high_water:
            lease = self.resources.hooks().acquire(byte_count - self._catalog_high_water, purpose)
            self.retain(lease)
            self._catalog_high_water = byte_count
        return True

    def close(self):
        try:
            while self._stores:
                self._stores[-1].close(); self._stores.pop()
            self._source_scopes.close()
            if self._scratch is not None:
                self._scratch.release(); self._scratch = None
            while self._retired:
                value, method = self._retired[0]
                getattr(value, method)(); self._retired.pop(0)
            self.resources.close()
        except BaseException as error:
            error.retirement_owner = self
            raise

    def remember(self, relative, *, expected=None):
        path = self.destination / relative
        info, sha = _file(path, expected=expected)
        self.files[relative] = {"path": relative, "bytes": info[2], "sha256": sha}

    def copy(self, source, relative, *, expected=None, pending_census=None):
        if pending_census is not None:
            from .ultra_inherited_imagination_files import _PendingImaginationCensus, _PENDING_CENSUSES
            if type(pending_census) is not _PendingImaginationCensus or pending_census not in _PENDING_CENSUSES:
                raise TypeError("pending DATA copy cannot use a caller source-reader callback")
            return pending_census.copy_external(self, relative, source, expected)
        source, target = Path(source), self.destination / relative
        _safe_ancestors(source.parent)
        before, sha = _file(source, expected=expected)
        target.parent.mkdir(parents=True, exist_ok=True)
        _safe_ancestors(target.parent)
        lease = self.resources.reserve_spill(before[2] + 65536, "Ultra exact native identity file " + relative)
        try:
            lease.bind_path(target)
            fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            digest = hashlib.sha256()
            try:
                with target.open("xb") as output:
                    while True:
                        block = os.read(fd, 65536)
                        if not block: break
                        output.write(block); digest.update(block)
                    output.flush(); os.fsync(output.fileno())
            finally: os.close(fd)
            if digest.hexdigest() != sha or _file(source, expected=sha)[0] != before:
                raise ValueError("Ultra immutable source changed while staging its owned copy")
            lease.commit(path=target)
            self.sources[str(source)] = (before, sha)
            self.remember(relative, expected=sha)
        finally: self.retain(lease)

    def write(self, relative, data):
        target = self.destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        _safe_ancestors(target.parent)
        lease = self.resources.reserve_spill(len(data) + 65536, "Ultra runtime identity metadata " + relative)
        try:
            lease.bind_path(target)
            with target.open("xb") as output:
                output.write(data); output.flush(); os.fsync(output.fileno())
            lease.commit(path=target)
            self.remember(relative, expected=hashlib.sha256(data).hexdigest())
        finally: self.retain(lease)

    def source_store(self, relative, pointer):
        root = self.source / relative
        _safe_ancestors(root)
        _regular((root / "OWNER.json").lstat())
        manifest = root / pointer.generation / "manifest.json"
        _safe_ancestors(manifest.parent); _regular(manifest.lstat())
        size = manifest.stat().st_size
        lease = self.resources.hooks().acquire(size * 64 + 65536, "Ultra retained source Store2 typed metadata and file inventory")
        self.retain(lease)
        raw = _json(manifest.read_bytes(), 128)
        store = UltraStateStore.open_immutable(root, pointer.owner_scope, metadata_budget_bytes=max(8 * 1024 * 1024, size),
            payload_budget_bytes=_MAX, chunk_bytes=65536, max_depth=128, max_nodes=1000000,
            reserve=self.resources.reserve_ram)
        self._stores.append(store)
        state = store.load(pointer, lazy=True)
        return store, state, raw

    def copy_store(self, relative, pointer, manifest):
        root = self.destination / relative
        root.parent.mkdir(parents=True, exist_ok=True)
        store = next((item for item in self._stores if item.root == root), None)
        if store is None:
            store = UltraStateStore(root, pointer.owner_scope, metadata_budget_bytes=max(8 * 1024 * 1024, metadata_bound(manifest)),
                payload_budget_bytes=_MAX, chunk_bytes=65536, max_depth=128, max_nodes=1000000,
                reserve=self.resources.reserve_ram, reserve_spill=self.resources.reserve_spill)
            self._stores.append(store)
        generation = relative + "/" + pointer.generation
        if not (self.destination / generation).exists():
            (self.destination / generation / "blobs").mkdir(parents=True)
            for name in ("generation.json", "manifest.json"):
                source = self.source / generation / name
                self.copy(source, generation + "/" + name,
                    expected=pointer.manifest_sha256 if name == "manifest.json" else None)
            for blob in manifest["blobs"]:
                name = generation + "/blobs/" + blob["sha256"] + ".bin"
                self.copy(self.source / name, name, expected=blob["sha256"])
        store.recover_current(pointer)
        for name in ("OWNER.json", "LOCK", "CURRENT"): self.remember(relative + "/" + name)
        return store

    def validate_sources(self):
        for guard in self._source_guards: guard.validate()
        for name, (identity, sha) in self.sources.items():
            if _file(name, expected=sha)[0] != identity:
                raise ValueError("Ultra original source identity changed before staged parent publication")
        for relative, descriptor in self.files.items():
            info, _sha = _file(self.destination / relative, expected=descriptor["sha256"])
            if info[2] != descriptor["bytes"]:
                raise ValueError("Ultra staged target file changed before parent publication")

    def hold_source_guard(self, guard):
        retained = self._source_scopes.enter_context(guard)
        self._source_guards.append(retained)
        return retained

    def remember_store(self, store, pointer):
        relative = store.root.relative_to(self.destination).as_posix()
        for name, record in (("OWNER.json", {"format": "omni-ultra-state-owner", "version": 1, "owner": pointer.owner_scope}),
                ("CURRENT", pointer.record())):
            self.remember(relative + "/" + name, expected=_digest(record))
        self.remember(relative + "/LOCK", expected=hashlib.sha256(b"\x00").hexdigest())
        prefix = relative + "/" + pointer.generation + "/"
        self.remember(prefix + "generation.json", expected=_digest({"format": "omni-ultra-state-generation", "version": 1,
            "owner": pointer.owner_scope, "generation": pointer.generation, "revision": pointer.revision}))
        self.remember(prefix + "manifest.json", expected=pointer.manifest_sha256)
        path = self.destination / (prefix + "manifest.json")
        with self.resources.reserve_ram(path.stat().st_size * 40 + 65536, "Ultra staged exact Store2 file closure"):
            manifest = _json(path.read_bytes(), 128)
        for blob in manifest["blobs"]:
            self.remember(prefix + "blobs/" + blob["sha256"] + ".bin", expected=blob["sha256"])

    def write_receipt_manifest(self):
        """Transport-only bounded JSONL; never one enormous stdout frame."""
        path = self.destination / ".ultra-stage-receipt.jsonl"
        bound = sum(len(name.encode("utf-8")) + 256 for name in self.files)
        lease = self.resources.reserve_spill(bound + 65536, "Ultra streamed identity transfer receipt")
        digest, size = hashlib.sha256(), 0
        try:
            lease.bind_path(path)
            with path.open("xb") as output:
                for name in sorted(self.files):
                    raw = canonical(self.files[name]) + b"\n"
                    if len(raw) > 256 * 1024: raise ValueError("Ultra transfer receipt path exceeds its bounded line protocol")
                    output.write(raw); digest.update(raw); size += len(raw)
                output.flush(); os.fsync(output.fileno())
            if size > bound: raise ValueError("Ultra transfer receipt exceeded its admitted byte envelope")
            lease.commit(path=path)
            self.validate_sources()
            identity, sha = _file(path, expected=digest.hexdigest())
            if identity[2] != size: raise ValueError("Ultra transfer receipt changed before its descriptor was returned")
            return {"path": path.name, "bytes": size, "sha256": sha, "entries": len(self.files)}
        finally: self.retain(lease)


def _encoded_map(value):
    if type(value) is not dict or value.get("kind") != "map" or set(value) != {"kind", "entries"}:
        raise ValueError("Ultra runtime owner needs its exact typed mapping")
    entries = value["entries"]
    if type(entries) not in (list, tuple) or any(type(item) not in (list, tuple) or len(item) != 2 or type(item[0]) is not str for item in entries):
        raise ValueError("Ultra runtime typed mapping entries are invalid")
    result = dict(entries)
    if len(result) != len(entries): raise ValueError("Ultra runtime typed mapping repeats a field")
    return result


def _with_map(value, values):
    return dict(value, entries=type(value["entries"])((key, values[key]) for key, _item in value["entries"]))


def _rekey_tree(value, source_id, target_id, identities):
    if type(value) in (list, tuple): return type(value)(_rekey_tree(item, source_id, target_id, identities) for item in value)
    if type(value) is not dict: return value
    if value.get("kind") == "map":
        fields = _encoded_map(value)
        original = dict(fields)
        if fields.get("format") == "omni-ultra-private-execution-rng":
            from .ultra_execution_checkpoint import private_rng_marker
            if fields != private_rng_marker(source_id): raise ValueError("Ultra private RNG marker has a foreign runtime owner")
            fields["brainId"] = target_id
        if fields.get("format") == "omni-ultra-working-source":
            if fields.get("ownerId") != "working:" + source_id: raise ValueError("Ultra suspended source has a foreign accepted owner")
            fields["ownerId"] = "working:" + target_id
        for key, item in original.items():
            if key == "observationId" and type(item) is str and item in identities:
                fields[key] = identities[item]
            elif key == "observationIds" and type(item) is dict and item.get("kind") in ("list", "tuple", "set"):
                fields[key] = dict(item, items=type(item["items"])(identities.get(identity, identity) for identity in item["items"]))
            elif fields[key] is item:
                fields[key] = _rekey_tree(item, source_id, target_id, identities)
        return _with_map(value, fields)
    return {key: _rekey_tree(item, source_id, target_id, identities) for key, item in value.items()}


def _rekey_inbox(value, source_id, target_id, resources):
    from .chat_tool_observation import ChatToolObservationInbox
    original = ChatToolObservationInbox.from_suspension_state(value, source_id, value["turnId"], lambda _size: True,
        reserve_parse=resources.reserve_ram)
    original.close()
    names = ("format", "brainId", "turnId", "neuralActionId", "actionEventId", "executionId", "toolId", "action", "completedAt", "payloadSha256")
    identities, receipts = {}, {}
    for old_id, receipt in value["receipts"].items():
        item = dict(receipt, brainId=target_id)
        identity = hashlib.sha256("\0".join(item[key] for key in names).encode()).hexdigest()
        identities[old_id] = identity; receipts[identity] = dict(item, observationId=identity)
    result = dict(value, brainId=target_id, seen=[identities[item] for item in value["seen"]], receipts=receipts,
        pending=[dict(item, brainId=target_id, observationId=identities[item["observationId"]]) for item in value["pending"]])
    restored = ChatToolObservationInbox.from_suspension_state(result, target_id, result["turnId"], lambda _size: True,
        reserve_parse=resources.reserve_ram)
    restored.close()
    return result, identities


def _stage_execution(stage, metadata, target_id):
    value = metadata.get("ultra_execution")
    if value is None: return None, {}, None
    from .connected_execution import _verify_files
    from .ultra_execution_checkpoint import validate_ultra_manifest
    validate_ultra_manifest(value)
    source_id, checkpoint = metadata["brain_id"], value["checkpointId"]
    names = _verify_files(stage.source, value, require_supported=False)
    prefix = ".execution/" + checkpoint + "/"
    for name, descriptor in value["files"].items(): stage.copy(stage.source / (prefix + name), prefix + name, expected=descriptor["sha256"])
    for name in names:
        stage.copy(stage.source / (prefix + "diagnostic/" + name), prefix + "diagnostic/" + name)
    diagnostic = stage.source / (prefix + "diagnostic/manifest.json")
    diagnostic_identity, diagnostic_sha = _file(diagnostic, expected=value["journal"]["manifestSha256"])
    stage.sources[str(diagnostic)] = (diagnostic_identity, diagnostic_sha)
    body = _json(diagnostic.read_bytes(), 128)
    provenance = {"format": "omni-ultra-original-execution-identity", "version": 1,
        "sourceBrainId": source_id, "checkpointId": checkpoint,
        "manifestSha256": _digest(value), "manifest": value,
        "diagnosticManifestSha256": _digest(body), "diagnosticManifest": body}
    stage.write("origin/ultra-runtime-identities/" + _digest(provenance) + ".json", canonical(provenance))
    from .ultra_identity_provenance import proof_reference
    reference = proof_reference(provenance)
    binding = dict(value["binding"], brainId=target_id)
    binding_id = _digest(binding)
    body["bindingId"] = binding_id
    stage.write(prefix + "diagnostic/manifest.json", canonical(body))
    identities, worker = {}, dict(value["worker"], brainId=target_id)
    if "inbox" in worker:
        worker["inbox"], identities = _rekey_inbox(worker["inbox"], source_id, target_id, stage.resources)
    result = dict(value, brainId=target_id, binding=binding, bindingId=binding_id, worker=worker,
        payload=_rekey_tree(value["payload"], source_id, target_id, identities),
        journal=dict(value["journal"], bindingId=binding_id, manifestSha256=_digest(body)))
    validate_ultra_manifest(result)
    stage.write(prefix + "m-" + _digest(result) + ".json", canonical(result))
    stage.write(".execution/active.json", canonical({"brainId": target_id, "checkpointId": checkpoint, "manifestSha256": _digest(result)}))
    unloaded = stage.source / ".execution/unloaded.json"
    if unloaded.exists():
        stage.sources[str(unloaded)] = _file(unloaded)
        old = _json(unloaded.read_bytes(), 16)
        if old != {"brainId": source_id, "explicitLoadRequired": True}: raise ValueError("Ultra unloaded marker has another runtime owner")
        stage.write(".execution/unloaded.json", canonical(dict(old, brainId=target_id)))
    return result, identities, reference


def _stage_conversation(stage, metadata, target_id):
    from .conversation_ledger import NeuralConversationLedger
    source = stage.source / "conversation.sqlite3"
    _regular(source.lstat()); _safe_ancestors(source.parent)
    target = stage.destination / "conversation.sqlite3"
    lease = stage.resources.reserve_spill(source.stat().st_size * 2 + 1024 * 1024, "Ultra exact conversation identity backup")
    try:
        lease.bind_path(target)
        connection = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
        output = sqlite3.connect(target)
        try:
            connection.execute("PRAGMA query_only=ON"); connection.execute("PRAGMA cache_size=-256")
            output.execute("PRAGMA journal_mode=DELETE"); output.execute("PRAGMA synchronous=FULL")
            connection.backup(output, pages=64)
        finally: output.close(); connection.close()
        ledger = NeuralConversationLedger(target, metadata["brain_id"])
        try:
            ledger.integrity()
            saved = metadata["conversation"]
            ledger.truncate_after_head(saved["headSequence"], saved["headSha256"])
            if ledger.summary() != saved: raise ValueError("Ultra copied conversation lost its committed original head")
            ledger.connection.execute("UPDATE meta SET value=? WHERE key='brain_id'", (target_id,))
            ledger.connection.commit()
        finally: ledger.close()
        with target.open("rb") as handle: os.fsync(handle.fileno())
        lease.commit(path=target); stage.remember("conversation.sqlite3")
    finally: stage.retain(lease)


def _rekey_clocks(value, source_id, target_id):
    if value is None: return None
    from .ultra_live_clock import FORMAT as CLOCK_FORMAT
    if (type(value) is not dict or set(value) != {"format", "version", "ownerId", "sessions"}
            or value["format"] != CLOCK_FORMAT or value["version"] != 1 or value["ownerId"] != source_id):
        raise ValueError("Ultra live-clock source has a foreign runtime identity")
    sessions = []
    for record in value["sessions"]:
        session = record["sessionId"]
        suffix = ":capture:" + hashlib.sha256(session.encode()).hexdigest()
        clock = record["clock"]
        if clock.get("owner_id") != source_id + suffix: raise ValueError("Ultra capture clock lost its explicit session owner")
        sessions.append(dict(record, clock=dict(clock, owner_id=target_id + suffix)))
    return dict(value, ownerId=target_id, sessions=sessions)


def _stage_connected_sources(stage, original, pointer, *, inherited_agent_fork=None):
    """Copy only the selected recursive SOURCE/CURRENT immutable closure.

    A runtime identity belongs to the outer host, not its learned children.
    Their original names, owners, source authors and complete parent bytes
    therefore remain exact. The read-only source capability stays held until
    after the outer publication and verifies every selected source again.
    """
    from .ultra_connected_complete_header import validate_connected_complete_header
    from .ultra_private_parent import _open_immutable_parent_source
    header = validate_connected_complete_header(original["ultra_connected"], metadata=original)
    source = _open_immutable_parent_source(stage.source, "runtime-rebind:" + original["brain_id"],
        policy=stage.resources.policy)
    stage.retain(source, "close")
    stage._source_guards.append(source)
    if source.metadata != original or source.pointer != pointer:
        raise ValueError("connected runtime identity source differs from its selected complete parent")
    historical_queue = None
    if inherited_agent_fork is not None:
        from .ultra_connected_execution_files import require_inherited_agent_fork_source
        historical_queue = require_inherited_agent_fork_source(source, inherited_agent_fork)
    from .ultra_inherited_imagination_files import pending_imagination_file_census
    for relative, physical, size, sha in source.snapshot_files():
        if not relative.startswith("ultra-connected/"):
            continue  # top-level owners are explicitly staged/rebound below
        stage.copy(physical, relative, expected=sha,
            pending_census=pending_imagination_file_census(source, physical))
        if stage.files[relative]["bytes"] != size:
            raise ValueError("connected selected child changed its exact byte inventory")
    from .ultra_connected_execution_files import native_connected_execution_snapshot_entries
    for relative, physical, size, sha in native_connected_execution_snapshot_entries(source,
            historical_root_only=inherited_agent_fork is not None):
        existing = stage.files.get(relative)
        if existing is None:
            stage.copy(physical, relative, expected=sha,
                pending_census=pending_imagination_file_census(source, physical))
        elif existing != {"path": relative, "bytes": size, "sha256": sha}:
            raise ValueError("native inherited closure conflicts with its exact selected child file")
        if stage.files[relative]["bytes"] != size:
            raise ValueError("native inherited file changed its exact byte inventory")
    source.validate()
    for relative, data, sha in source.generated_snapshot_files():
        if relative in stage.files:
            if stage.files[relative]["sha256"] != sha: raise ValueError("derived pending DATA conflicts with its original snapshot")
        else: stage.write(relative, data)
    return header, source, historical_queue


def _copy_metadata_identity_sources(stage, metadata, source=None):
    """Selected historical proof roots; never a directory inventory."""
    from .ultra_metadata_identity import validate_metadata_identity_provenance, validate_proof_source
    value = validate_metadata_identity_provenance(metadata)
    if value is None: return source
    if source is None:
        from .ultra_private_parent import _open_immutable_parent_source
        source = _open_immutable_parent_source(stage.source, "runtime-identity-proof-source", policy=stage.resources.policy)
        stage.retain(source, "close"); stage._source_guards.append(source)
    for proof in value["proofs"]:
        matches = [cap for cap in source._proof_copies if cap.engine == source.engine / proof["enginePath"]]
        if len(matches) != 1: raise ValueError("runtime identity source lost its exact selected metadata proof root")
        cap = matches[0]; validate_proof_source(metadata, proof, cap)
        for relative, physical, _size, digest in cap.snapshot_files():
            stage.copy(physical, proof["enginePath"] + "/" + relative, expected=digest)
    return source


def _stage_stopped_identity_proof(stage, metadata, rebased, source):
    """Authenticate and retain original Stop BEFORE removing its new-root tag."""
    from .ultra_metadata_identity import FIELD, append_metadata_identity_proof, validate_proof_source
    from .ultra_private_parent import _open_immutable_parent_source
    if source is None:
        source = _open_immutable_parent_source(stage.source, "stopped-runtime-identity-source", policy=stage.resources.policy)
        stage.retain(source, "close"); stage._source_guards.append(source)
    if source.metadata.get("ultraMetadataPublication") is None or source.metadata.get("ultra_state") is None:
        raise ValueError("stopped runtime identity needs its genuine verified complete Stop ancestry")
    if {key: value for key, value in source.metadata.items() if key != "ultra_state"} != metadata:
        raise ValueError("stopped runtime identity differs from its actually verified original source")
    provenance, proof = append_metadata_identity_proof(rebased, source)
    for relative, physical, _size, digest in source.snapshot_files():
        stage.copy(physical, proof["enginePath"] + "/" + relative, expected=digest)
    copied = _open_immutable_parent_source(stage.destination / proof["enginePath"],
        "stopped-runtime-original-proof", policy=stage.resources.policy)
    stage.retain(copied, "close"); stage._source_guards.append(copied)
    validate_proof_source(rebased, proof, copied)
    rebased[FIELD] = provenance
    rebased.pop("ultraMetadataPublication")


def _require_agent_fork_source(metadata, boundary):
    """A committed snapshot can omit only its actual selected Spawn cursor."""
    if (type(boundary) is not tuple or len(boundary) not in {3, 4} or any(type(part) is not str for part in boundary)):
        raise ValueError("native agent fork requires a closed parent checkpoint/turn/action boundary")
    if len(boundary) == 4:
        from .connected_execution import validated_connected_executions
        rows = validated_connected_executions(metadata.get("connected_executions"))["entries"]
        entry = next((row for row in rows if row["id"] == boundary[3]), None)
        if (metadata.get("ultra_connected") is None or metadata.get("ultra_execution") is not None or entry is None
                or entry["status"] != "suspended" or entry["rootTurnId"] != boundary[1]
                or entry.get("resumeCheckpointId") != boundary[0]):
            raise ValueError("native agent fork needs its committed root and exact inherited Spawn")
        return
    from .ultra_execution_checkpoint import validate_ultra_manifest
    from .best_work_boundary import pending_best_work_deferred_action
    held = metadata.get("ultra_execution")
    validate_ultra_manifest(held)
    if (held["checkpointId"] != boundary[0] or held["frontier"]["turnId"] != boundary[1]
            or held["status"] != "suspended" or held["phase"] not in {"selected-replay", "single-pass"}
            or pending_best_work_deferred_action(held["worker"]) != boundary[2]):
        raise ValueError("native agent fork no longer owns the selected pending Spawn frontier")


def stage_rebound_complete_parent(source_engine, destination_engine, new_brain_id, *, policy, new_brain_name=None,
                                  stream_receipt=False, agent_fork=None):
    """Create an independently verifiable native stage; never load a model."""
    if type(stream_receipt) is not bool: raise TypeError("Ultra transfer receipt protocol flag must be boolean")
    retry_stage_retirements()
    source, destination = _safe_ancestors(source_engine), Path(destination_engine).absolute()
    _safe_ancestors(destination.parent); _id(new_brain_id)
    if new_brain_name is not None and (type(new_brain_name) is not str or not new_brain_name.strip()
            or len(new_brain_name) > 120 or any(ord(character) < 32 for character in new_brain_name)):
        raise ValueError("Ultra copied brain name must be a nonempty string of at most 120 characters")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Ultra runtime identity stage must be separate from its original engine")
    head_path = source / "brain.json"
    source_head, source_sha = _file(head_path)
    with policy.reserve_ram(source_head[2] * 40 + 16 * 1024 * 1024, "Ultra complete runtime identity metadata"):
        original = _json(head_path.read_bytes(), 128)
        pointer, metadata = validate_parent(original)
        if (metadata.get("config") or {}).get("hardware_tier") != "ultra-workstation":
            raise ValueError("native runtime identity staging requires an explicit Ultra parent")
        if metadata["brain_id"] == new_brain_id: raise ValueError("Ultra identity staging needs a different runtime brain")
        if agent_fork is not None:
            _require_agent_fork_source(metadata, agent_fork)
        if (metadata.get("ultra_idle_speech") is not None or metadata.get("completed_idle_speech")
                or metadata.get("completed_idle_handoffs")):
            raise ValueError("idle speech runtime identity rebind requires its exact original-job provenance; source is preserved without destination writes")
        connected = metadata.get("ultra_connected") is not None
        if (metadata.get("connected_regions") is not None) != connected:
            raise ValueError("native connected forests require their exact complete2 component header")
        validate_native_identity(metadata["nativeIdentity"])
        destination.mkdir(mode=0o700)  # exclusive ownership, never an existing mixed tree
        stage = _Stage(source, destination, policy)
        stage.sources[str(head_path)] = (source_head, source_sha)
        try:
            host_source, state, _host_manifest = stage.source_store("ultra-state/host", pointer)
            if state.get("metadata") != metadata or state.get("brainId") != metadata["brain_id"] or state.get("revision") != pointer.revision:
                raise ValueError("Ultra source host Store differs from its authoritative parent")
            identity_source = None
            historical_queue = None
            if connected:
                header, identity_source, historical_queue = _stage_connected_sources(stage, original, pointer,
                    inherited_agent_fork=agent_fork if agent_fork is not None and len(agent_fork) == 4 else None)
                if type(state.get("version")) is not int or state["version"] != 2 or state.get("connected") != header:
                    raise ValueError("connected source host lost its exact complete2 child closure")
            neural = component_pointer(metadata["mutable_state"], NEURAL_COMPONENT)
            memory = component_pointer(metadata["substrate"]["persistence"], MEMORY_COMPONENT)
            for relative, child in (("ultra-state/neural", neural), ("ultra-state/memory", memory)):
                _store, _state, manifest = stage.source_store(relative, child)
                stage.copy_store(relative, child, manifest)
            rebased = dict(metadata, brain_id=new_brain_id,
                runtimeIdentityRebind=append_rebind(metadata, pointer, new_brain_id))
            identity_source = _copy_metadata_identity_sources(stage, metadata, identity_source)
            if metadata.get("ultraMetadataPublication") is not None:
                _stage_stopped_identity_proof(stage, metadata, rebased, identity_source)
            if new_brain_name is not None:
                rebased["name"] = new_brain_name
                rebased["config"] = dict(rebased["config"], name=new_brain_name)
            from .ultra_identity_provenance import FIELD, IdentityProofBoundary, append_proof, validate_provenance
            proofs = stage._source_scopes.enter_context(IdentityProofBoundary(source, metadata,
                resources=stage.resources, retain=stage.retain))
            stage._source_guards.append(proofs)
            prior_provenance = validate_provenance(metadata)
            if prior_provenance is not None:
                for record in prior_provenance["proofs"]:
                    stage.copy(source / record["path"], record["path"], expected=record["sha256"])
            if agent_fork is None:
                execution, identities, reference = _stage_execution(stage, metadata, new_brain_id)
                if execution is not None: rebased["ultra_execution"] = execution
                if reference is not None: rebased[FIELD] = append_proof(rebased, reference)
            else:
                # The selected cursor/ledger still belongs to the original
                # parent. Adopt the exact learned owners, not that invocation.
                rebased.pop("ultra_execution", None)
                if historical_queue is not None:
                    # No live parent turn is attached to this child. Preserve
                    # the complete sealed component pointers and past receipts.
                    rebased["connected_executions"] = historical_queue
                identities = {}
            _stage_conversation(stage, metadata, new_brain_id)
            if "ultra_live_observation_clocks" in rebased:
                rebased["ultra_live_observation_clocks"] = _rekey_clocks(rebased["ultra_live_observation_clocks"], metadata["brain_id"], new_brain_id)
            refinement = rebased.get("ultra_refinement_head")
            if refinement is not None:
                from .ultra_refinement_host import validate_refinement_head, refinement_store_path
                validate_refinement_head(refinement)
                relative = refinement_store_path(refinement)
                for field in ("evidence", "before", "after"):
                    child = StatePointer.from_record(refinement[field])
                    _store, _state, manifest = stage.source_store(relative, child)
                    stage.copy_store(relative, child, manifest)
            from .whole_brain_catalog import iter_catalog_lineage_files
            for relative, _size, sha in iter_catalog_lineage_files(source, metadata, admit=stage.admit_catalog):
                if relative not in stage.files: stage.copy(source / relative, relative, expected=sha)
            from .ultra_whole_brain_catalog import rebuild_persisted_ultra_whole_brain_catalog
            rebased["whole_brain_catalog"] = rebuild_persisted_ultra_whole_brain_catalog(source, destination, rebased,
                resources=stage.resources, retain=stage.retain, _hold_source_guard=stage.hold_source_guard)
            from .whole_brain_catalog import iter_catalog_files
            for relative, _size, sha in iter_catalog_files(destination, rebased, admit=stage.admit_catalog):
                stage.remember(relative, expected=sha)
            accepted = state["acceptedWorking"]
            if accepted is not None:
                fields = _encoded_map(accepted["tree"])
                if fields.get("ownerId") != "working:" + metadata["brain_id"]:
                    raise ValueError("Ultra accepted source ledger has a foreign runtime identity")
                fields["ownerId"] = "working:" + new_brain_id
                accepted = dict(accepted, tree=_rekey_tree(_with_map(accepted["tree"], fields), metadata["brain_id"], new_brain_id, identities))
            revision = pointer.revision + 1
            # The authoritative brain.json has JSON lists, whereas derived
            # catalog builders may return tuples. Freeze only metadata into
            # that exact representation; typed activity keeps its tuple tags.
            rebased = _json(canonical(rebased), 128)
            new_state = dict(state, brainId=new_brain_id, revision=revision, metadata=rebased, acceptedWorking=accepted)
            root = destination / "ultra-state/host"
            host = UltraStateStore(root, "brain-ultra-complete:" + hashlib.sha256(new_brain_id.encode()).hexdigest(),
                metadata_budget_bytes=max(8 * 1024 * 1024, metadata_bound(new_state)), payload_budget_bytes=_MAX,
                chunk_bytes=65536, max_depth=128, max_nodes=1000000,
                reserve=stage.resources.reserve_ram, reserve_spill=stage.resources.reserve_spill)
            stage._stores.append(host)
            parent = host.save(_stream_paged_leaves(new_state, host.chunk_bytes), revision, validate_source=stage.validate_sources)
            stage.remember_store(host, parent)
            published = dict(rebased, ultra_state={"format": COMPLETE_FORMAT, "version": COMPLETE_VERSION,
                "pointer": parent.record(), "metadataSha256": _digest(rebased)})
            validate_parent(published, new_brain_id)
            # The stage is private. Install its one authoritative parent only
            # after every source/file check and admission callback has ended.
            temporary = destination / (".brain-" + uuid.uuid4().hex + ".tmp")
            data = canonical(published)
            parent_lease = stage.resources.reserve_spill(len(data) + 65536, "Ultra rebound authoritative parent")
            try:
                parent_lease.bind_path(destination / "brain.json")
                with temporary.open("xb") as output:
                    output.write(data); output.flush(); os.fsync(output.fileno())
                stage.validate_sources()
                if (destination / "brain.json").exists(): raise FileExistsError("Ultra private stage parent unexpectedly exists")
                os.replace(temporary, destination / "brain.json")
                parent_lease.commit(path=destination / "brain.json")
            finally: stage.retain(parent_lease)
            stage.remember("brain.json", expected=hashlib.sha256(data).hexdigest())
            descriptor = os.open(destination, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try: os.fsync(descriptor)
            finally: os.close(descriptor)
            for store in stage._stores:
                if destination not in store.root.parents: continue
                current = store.current_pointer()
                if current is None: continue
                stage.remember_store(store, current)
            for relative, _size, sha in iter_catalog_files(destination, published, admit=stage.admit_catalog):
                stage.remember(relative, expected=sha)
            receipt = {"format": FORMAT, "version": 2 if stream_receipt else 1,
                "sourceBrainId": metadata["brain_id"], "brainId": new_brain_id,
                "sourceParent": pointer.record(), "parent": parent.record(),
                "learnedOwnerIdsPreserved": True, "modelConstructed": False}
            if stream_receipt: receipt["fileManifest"] = stage.write_receipt_manifest()
            else: receipt["files"] = [stage.files[name] for name in sorted(stage.files)]
            return receipt
        except BaseException as error:
            error.ultra_failed_stage_path = str(destination)
            raise
        finally:
            _close_stage(stage)


__all__ = ["stage_rebound_complete_parent"]
