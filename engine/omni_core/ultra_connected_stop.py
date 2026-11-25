"""Unloaded inherited Stop through one real same-owner Complete parent CAS.

No brain/decoder constructor, neural load, original cursor rewrite, teacher or
generation is used. Only the exact already-published prefix may become a new
root conversation row. Immutable result/failed-generation evidence is retained.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
import threading

from .conversation_ledger import NeuralConversationLedger
from .ultra_complete_atomic import publish_complete_json
from .ultra_complete_state import validate_parent, _disk_head
from .ultra_host_activity_state import canonical, metadata_bound
from .ultra_host_resources import UltraHostResources
from .ultra_metadata_history import selected_stop_manifest
from .ultra_metadata_publication import (FIELD, make_metadata_publication, validate_stop_result,
    validate_publication_delta, expected_conversation)
from .ultra_native_rollback import _stream_paged_leaves
from .ultra_parent_rebind import _file
from .ultra_private_parent import _open_immutable_parent_source, UltraPrivateParentSource
from .ultra_state_store import UltraStateStore, _Directory, _safe_ancestors, _json
from .ultra_verified_store_source import UltraVerifiedStoreSource


_KEY, _RETIRED, _LOCK = object(), {}, threading.RLock()
_MAX = (1 << 53) - 1


class UltraUnloadedStopRecoveryRequired(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.operation_error = owner, cause
        self.committed, self.result, self.pointer = owner.committed, owner.result, owner.parent
        super().__init__("unloaded native Stop retains exact " + ("committed acknowledgement" if self.committed else "conversation rollback") + " custody")


class _StopPublication:
    def __init__(self, storage, brain_id, execution_id, policy):
        self.storage, self.engine = _safe_ancestors(storage), _safe_ancestors(Path(storage) / "engine")
        self.brain_id, self.execution_id, self.policy = brain_id, execution_id, policy
        self.resources, self.scopes = UltraHostResources(policy), ExitStack()
        self._key, self.thread = _KEY, threading.get_ident()
        self.source = self.ledger = self.host_store = self.result = self.parent = None
        self.retired, self.sources, self.head = [], [], None
        self.committed, self.appended, self.closed = False, False, False
        self.expected_conversation, self.result_path, self.result_file = None, None, None

    def retain(self, value, method="release"):
        if value is not None: self.retired.append((value, method))

    @contextmanager
    def metadata_admission(self, size, purpose):
        # Keep response/source containers charged through all teardown
        # callbacks, not merely until the inner publish function returns.
        self.retain(self.resources.hooks().acquire(size, purpose))
        yield

    def require_source(self, source):
        if (self._key is not _KEY or self.closed or self.thread != threading.get_ident()
                or type(source) is not UltraPrivateParentSource or source is not self.source
                or source.source_engine != self.engine or source.engine != self.engine
                or not source._read_only_original or source.policy is not self.policy
                or source.parent_id != self.brain_id or self.committed):
            raise ValueError("unloaded Stop needs its exact same-owner immutable source transaction")

    def validate_conversation_source(self, source, path, descriptor):
        self.require_source(source)
        if (Path(path) != self.engine / "conversation.sqlite3" or self.ledger is None
                or self.ledger.path != Path(path) or not self.ledger.connection.in_transaction
                or descriptor != self._conversation_source):
            raise ValueError("unloaded Stop cannot exclude another file from immutable source validation")
        if self.ledger.integrity() != self.expected_conversation:
            raise ValueError("unloaded Stop conversation differs from its exact one-row source delta")

    def _open_conversation(self):
        path = self.engine / "conversation.sqlite3"
        self._conversation_source = self.source._stage.sources[str(path)]
        if _file(path) != self._conversation_source: raise ValueError("unloaded Stop conversation changed before its writer opened")
        connection = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0.0)
        connection.execute("PRAGMA cache_size=-256"); connection.execute("PRAGMA mmap_size=0")
        connection.execute("PRAGMA busy_timeout=0")
        ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
        ledger.path, ledger.brain_id, ledger.connection = path, self.brain_id, connection
        self.ledger = ledger
        if dict(connection.execute("SELECT key,value FROM meta")) != {"brain_id": self.brain_id, "format": ledger.FORMAT}:
            raise ValueError("unloaded Stop conversation lost its actual same-brain ledger schema")
        connection.execute("BEGIN IMMEDIATE")
        self.head = dict(self.source.metadata["conversation"])
        if ledger.integrity() != self.head:
            raise ValueError("unloaded Stop refuses unknown uncommitted conversation suffixes")
        pages = int(connection.execute("PRAGMA page_count").fetchone()[0])
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        for suffix, size in (("-journal", pages * page_size + 262144), ("-wal", pages * page_size + 262144), ("-shm", 65536)):
            lease = self.resources.reserve_spill(size, "Ultra prepaid unloaded Stop conversation journal")
            self.retain(lease); lease.bind_path(Path(str(path) + suffix))

    def _result(self, entry, prefix, epoch):
        path = self.engine / "connected-executions" / entry["id"] / "result.json"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True); _safe_ancestors(path.parent)
        if path.exists():
            before, sha = _file(path)
            with self.resources.reserve_ram(before[2] * 40 + 65536, "Ultra retained stopped-prefix result retry"):
                result = _json(path.read_bytes(), 128)
            validate_stop_result(result, entry, brain_id=self.brain_id, prefix=prefix, attention_epoch=epoch)
            if _file(path, expected=sha)[0] != before: raise ValueError("stopped-prefix retry receipt changed while reading")
        else:
            message = None if not prefix else {"id": hashlib.sha256(canonical(["inherited-stopped-prefix-1", entry["id"]])).hexdigest(),
                "role": "brain", "content": prefix, "created_at": datetime.now(timezone.utc).isoformat(),
                "turn_id": entry["rootTurnId"], "attention_epoch": epoch, "generation_end": "stopped",
                "inheritedNative": {"executionId": entry["id"], "parentId": entry["parentId"], "originalTurnId": entry["originalTurnId"]}}
            result = {"brainId": self.brain_id, "turnId": entry["rootTurnId"], "executionId": entry["id"], "text": prefix,
                "message": message, "stopped": True, "turnCommitted": False, "actions": [], "inheritedNative": True,
                "inputReceiptRetained": True, "learnedRuntimeResident": False, "idempotentCompletion": False}
            raw = canonical(result)
            lease = self.resources.reserve_spill(len(raw) + 65536, "Ultra immutable unloaded Stop result receipt")
            self.retain(lease); lease.bind_path(path)
            import os
            with path.open("xb") as output:
                output.write(raw); output.flush(); os.fsync(output.fileno())
            lease.commit(path=path)
        self.result_path, self.result_file = path, _file(path)
        self.result = result
        return result

    def validate(self):
        self.source.validate_metadata_publication(self)
        if self.result_path is not None and _file(self.result_path) != self.result_file:
            raise ValueError("unloaded Stop immutable result changed before parent publication")
        for guard in self.sources: guard.validate()
        return True

    def publish(self):
        from .connected_execution import validated_connected_executions
        self.source = _open_immutable_parent_source(self.engine, "unloaded-stop:" + self.execution_id, policy=self.policy)
        metadata = self.source.metadata
        if (metadata["brain_id"] != self.brain_id or metadata.get("ultra_connected") is None
                or (metadata.get("config") or {}).get("hardware_tier") != "ultra-workstation"):
            raise ValueError("unloaded native Stop requires its actual connected Complete2 parent")
        queue = validated_connected_executions(metadata.get("connected_executions"))
        matches = [row for row in queue["entries"] if row["id"] == self.execution_id]
        if len(matches) != 1: raise ValueError("unloaded native Stop has no exact committed inherited entry")
        entry = matches[0]
        if entry["status"] in ("complete", "stopped"):
            from .ultra_connected_execution_files import _sources, _completion_source
            if entry.get("completion") is None: raise ValueError("native terminal queue entry lost its exact result receipt")
            path = _completion_source(self.source, entry, _sources(self.source))
            before, sha = _file(path, expected=entry["completion"]["sha256"])
            with self.resources.reserve_ram(before[2] * 40 + 65536, "Ultra idempotent inherited Stop result"):
                value = _json(path.read_bytes(), 128)
            if _file(path, expected=sha)[0] != before: raise ValueError("terminal native Stop result changed")
            return dict(value, brainId=self.brain_id, idempotentCompletion=True, actions=[])
        if metadata.get("ultra_execution") is not None or metadata.get("ultra_idle_speech") is not None:
            raise ValueError("unloaded inherited Stop cannot invalidate a distinct root-owned suspended cursor")
        manifest = selected_stop_manifest(self.engine, entry, policy=self.policy)
        prefix = manifest["presentation"]["publishedText"]
        epoch = (metadata.get("fresh_attention_boundary") or {}).get("epoch", 0)
        if type(epoch) is not int or epoch < 0: raise ValueError("native Stop attention epoch is malformed")
        with self.metadata_admission(metadata_bound(metadata) * 24 + len(prefix.encode("utf-8")) * 12 + 4 * 1024 * 1024,
                "Ultra bounded unloaded Stop metadata and conversation source"):
            source_store, state, _manifest = self.source._stage.source_store("ultra-state/host", self.source.pointer)
            self._open_conversation()
            result = self._result(entry, prefix, epoch)
            self.expected_conversation = expected_conversation(self.head, result["message"])
            if result["message"] is not None:
                self.appended = True
                self.ledger.append("message", (result["message"],))
                self.ledger.connection.execute("BEGIN IMMEDIATE")
            if self.ledger.integrity() != self.expected_conversation: raise ValueError("native Stop prefix did not produce its exact chained row")
            updated = _json(canonical({key: value for key, value in metadata.items() if key != "ultra_state"}), 128)
            rows = updated["connected_executions"]["entries"]
            selected = next(row for row in rows if row["id"] == entry["id"])
            relative = self.result_path.relative_to(self.storage).as_posix()
            selected.update(status="stopped", completion={"resultPath": relative,
                "sha256": self.result_file[1], "turnId": entry["rootTurnId"]})
            updated.update(conversation=self.expected_conversation, updated_at=datetime.now(timezone.utc).isoformat())
            updated.pop("ultraLiveBoundary", None)
            updated[FIELD] = make_metadata_publication(metadata["ultra_state"], entry["id"], relative,
                self.result_file[1], brain_id=self.brain_id)
            self.host_store = UltraStateStore(self.engine / "ultra-state/host", self.source.pointer.owner_scope,
                metadata_budget_bytes=max(8 * 1024 * 1024, metadata_bound(state) * 4), payload_budget_bytes=_MAX,
                chunk_bytes=65536, max_depth=128, max_nodes=1000000,
                reserve=self.resources.reserve_ram, reserve_spill=self.resources.reserve_spill)
            current = self.host_store.current_pointer()
            revision = max(self.source.pointer.revision, -1 if current is None else current.revision) + 1
            new_state = dict(state, revision=revision, metadata=updated)
            validate_publication_delta(state, new_state, updated[FIELD], result, prefix=prefix)
            with _Directory.root(self.engine) as directory: head = _disk_head(directory)
            parent = self.host_store.save(_stream_paged_leaves(new_state, self.host_store.chunk_bytes), revision, validate_source=self.validate)
            guard = self.scopes.enter_context(UltraVerifiedStoreSource(self.host_store,
                resources=self.resources.hooks(), retain=self.retain))
            self.sources.append(guard)
            saved_state = self.host_store.load(parent, lazy=True, _verified_source=guard)
            validate_publication_delta(state, saved_state, updated[FIELD], result, prefix=prefix)
            self.parent = {"format": "omni-ultra-complete-brain-state", "version": 1,
                "pointer": parent.record(), "metadataSha256": hashlib.sha256(canonical(updated)).hexdigest()}
            published = dict(updated, ultra_state=self.parent); validate_parent(published, self.brain_id)
            def committed(): self.committed = True
            publish_complete_json(self.engine, published, self.validate, head, committed,
                resources=self.resources, retain=self.retain)
            return result

    def close(self):
        if self.closed: return
        try:
            if self.ledger is not None:
                if self.ledger.connection.in_transaction: self.ledger.connection.rollback()
                if self.appended and not self.committed:
                    self.ledger.truncate_after_head(self.head["headSequence"], self.head["headSha256"])
                    if self.ledger.integrity() != self.head: raise ValueError("native Stop rollback lost the exact original ledger head")
                    self.appended = False
                self.ledger.close(); self.ledger = None
            self.scopes.close()
            if self.host_store is not None: self.host_store.close(); self.host_store = None
            if self.source is not None: self.source.close(); self.source = None
            while self.retired:
                value, method = self.retired[0]; getattr(value, method)(); self.retired.pop(0)
            self.resources.close(); self.closed = True
        except BaseException as error: raise UltraUnloadedStopRecoveryRequired(self, error) from error


def retry_unloaded_stop_retirements():
    with _LOCK:
        for key, owner in tuple(_RETIRED.items()):
            owner.close(); _RETIRED.pop(key)


def stop_unloaded_native_connected_execution(storage, brain_id, execution_id, *, policy):
    retry_unloaded_stop_retirements()
    owner = _StopPublication(storage, brain_id, execution_id, policy)
    operation = None
    try: return owner.publish()
    except BaseException as error:
        operation = error
        if owner.committed:
            error.committed, error.result, error.pointer = True, owner.result, owner.parent
        raise
    finally:
        try: owner.close()
        except BaseException as cleanup:
            with _LOCK: _RETIRED[str(owner.engine)] = owner
            cleanup.operation_error = operation or cleanup.operation_error
            raise


__all__ = ["stop_unloaded_native_connected_execution", "retry_unloaded_stop_retirements", "UltraUnloadedStopRecoveryRequired"]
