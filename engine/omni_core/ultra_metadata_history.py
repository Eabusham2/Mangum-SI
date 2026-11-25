"""Read/verify exact prior host generations for metadata-only publications."""
from __future__ import annotations

from pathlib import Path
from contextlib import ExitStack
import hashlib
import os

from .ultra_metadata_publication import FIELD, canonical, validate_metadata_publication, validate_publication_delta
from .ultra_state_store import UltraStateStore, StatePointer, VerifiedBlob, _safe_ancestors, _json

_READ_RETIREMENTS = []


class UltraMetadataReadCustody:
    """Finite retry custody for source readers, FD guards and quota ACKs.

    A failed exit must not orphan read leases in a function-local list. This
    owns no model and publishes nothing; every retry retires only its exact
    already-held Store/guard/resource objects.
    """
    def __init__(self, store, resources):
        self.store, self.resources, self.scopes = store, resources, ExitStack()
        self.retired, self.closed = [], False

    def retain(self, value, method="release"):
        if value is not None and not any(item is value and name == method for item, name in self.retired):
            self.retired.append((value, method))

    def close(self):
        if self.closed: return
        try:
            self.scopes.close()
            if self.store is not None:
                self.store.close(); self.store = None
            while self.retired:
                value, method = self.retired[0]
                getattr(value, method)(); self.retired.pop(0)
            if self.resources is not None:
                self.resources.close(); self.resources = None
        except BaseException as cause:
            if self not in _READ_RETIREMENTS: _READ_RETIREMENTS.append(self)
            error = RuntimeError("Ultra immutable metadata reader retains pending cleanup acknowledgement")
            error.retirement_owner, error.operation_error, error.committed = self, cause, False
            raise error from cause
        self.closed = True
        if self in _READ_RETIREMENTS: _READ_RETIREMENTS.remove(self)

    retry_cleanup = close


def retry_metadata_read_retirements():
    for value in tuple(_READ_RETIREMENTS): value.close()


def selected_stop_manifest(engine, entry, *, policy):
    from .ultra_connected_execution_files import _logical_engine_path
    from .connected_execution import _digest, _verify_files
    from .execution_checkpoint import ExecutionCheckpointStore
    resumed = "resumeEnginePath" in entry
    path = _safe_ancestors(_logical_engine_path(engine, entry["resumeEnginePath" if resumed else "sourceEnginePath"]))
    manifest = ExecutionCheckpointStore(path, entry["parentId"], policy=policy).current(
        entry["resumeCheckpointId" if resumed else "sourceCheckpointId"])
    binding = entry["ultraNativeResume"]["bindingId"] if resumed else entry["sourceBindingId"]
    if (manifest.get("version") != 3
            or _digest(manifest) != entry["resumeManifestSha256" if resumed else "sourceManifestSha256"]
            or manifest.get("bindingId") != binding or manifest["frontier"]["turnId"] != entry["originalTurnId"]):
        raise ValueError("metadata-only Stop source capsule differs from its exact inherited binding")
    _verify_files(path, manifest, require_supported=False)
    return manifest


def publication_result(engine, receipt, *, policy):
    from .ultra_parent_rebind import _file
    relative = Path(receipt["resultPath"])
    path = Path(engine) / Path(*relative.parts[1:])
    _safe_ancestors(path.parent)
    before, sha = _file(path, expected=receipt["resultSha256"])
    with policy.reserve_ram(before[2] * 40 + 65536, "Ultra exact stopped-prefix completion receipt"):
        result = _json(path.read_bytes(), 128)
    if _file(path, expected=sha)[0] != before:
        raise ValueError("metadata-only Stop result changed while its source was read")
    return result


def iter_metadata_publication_history(engine, metadata, state, *, store, policy, _boundary=None):
    """Yield exact (prior full parent header, prior host state) after proof.

    Caller retains its actual immutable Store/file guards until publication or
    adoption. Revisions strictly decrease, so no fabricated depth cutoff, cycle
    acceptance, ancestry directory scan, neural construction or data replay is
    involved. The unchanged child pointers are checked against every real host.
    """
    engine = _safe_ancestors(engine)
    if (type(store) is not UltraStateStore or store._closed or Path(store.root) != engine / "ultra-state/host"
            or state.get("metadata") != {key: value for key, value in metadata.items() if key != "ultra_state"}):
        raise ValueError("metadata-only ancestry needs its actual selected same-engine host Store")
    current = state
    while FIELD in current["metadata"]:
        body = current["metadata"]
        receipt = validate_metadata_publication(body[FIELD], brain_id=body["brain_id"], parent_revision=current["revision"])
        pointer = StatePointer.from_record(receipt["sourceParent"]["pointer"])
        previous = store.load(pointer, lazy=True) if _boundary is None else _boundary.load_parent(pointer)
        if (type(previous) is not dict or type(previous.get("revision")) is not int
                or previous["revision"] != pointer.revision or previous.get("format") != "omni-ultra-complete-brain-state"
                or previous.get("version") != 2 or previous.get("brainId") != body["brain_id"]):
            raise ValueError("metadata-only ancestry lost its exact previous connected host generation")
        from .connected_execution import validated_connected_executions
        queue = validated_connected_executions(previous["metadata"].get("connected_executions"))
        matches = [row for row in queue["entries"] if row["id"] == receipt["executionId"]]
        if len(matches) != 1: raise ValueError("metadata-only ancestry lost its exact previous execution")
        manifest = selected_stop_manifest(engine, matches[0], policy=policy)
        result = publication_result(engine, receipt, policy=policy)
        if _boundary is not None: _boundary.hold_execution(matches[0], receipt)
        validate_publication_delta(previous, current, receipt, result, prefix=manifest["presentation"]["publishedText"])
        yield receipt["sourceParent"], previous
        current = previous
    from .ultra_identity_rebind import validate_child_revision
    from .ultra_connected_complete_header import _component
    validate_child_revision(current["metadata"], parent_revision=current["revision"],
        neural=_component(current["metadata"]["mutable_state"], "neural"),
        memory=_component(current["metadata"]["substrate"]["persistence"], "memory"))


def _tree_digest(value):
    digest = hashlib.sha256()
    def visit(item):
        kind = type(item)
        if kind is VerifiedBlob:
            digest.update(b"x" + str(item.size).encode() + b":" + item.sha256.encode()); return
        if kind is bytes:
            digest.update(b"x" + str(len(item)).encode() + b":" + hashlib.sha256(item).hexdigest().encode()); return
        if kind is dict:
            digest.update(b"d")
            for key, field in item.items(): visit(key); visit(field)
            digest.update(b"e"); return
        if kind in (tuple, list):
            digest.update(b"t" if kind is tuple else b"l")
            for field in item: visit(field)
            digest.update(b"e"); return
        raw = canonical(item)
        digest.update(str(len(raw)).encode() + b":" + raw)
    visit(value)
    return digest.digest()


class UltraMetadataHistoryBoundary:
    """Exact current/ancestor Store sources retained to adoption or root CAS."""
    def __init__(self, engine, metadata, state, *, store, resources, retain):
        self.engine, self.metadata, self.state = Path(engine), metadata, state
        self.store, self.resources, self.retain = store, resources, retain
        self.scopes, self.readers, self.entries = ExitStack(), [], []
        self.guard, self.active, self.signature = None, False, None

    def __enter__(self):
        from .ultra_whole_brain_catalog import _SourceGuard
        from .whole_brain_catalog import read_owned_json
        from .ultra_host_activity_state import metadata_bound
        try:
            self.guard = self.scopes.enter_context(_SourceGuard(self.engine, self.resources, self.retain))
            self.guard.admit(metadata_bound(self.state) * 8 + 131072, "Ultra metadata-only ancestry source metadata and hash scratch")
            self.guard.prepare("brain.json")
            actual = read_owned_json(self.engine, "brain.json", admit=self.guard.admit, _verified_source=self.guard)[0]
            if actual != self.metadata: raise ValueError("metadata-only ancestry differs from current authoritative parent")
            self.signature, self.active = _tree_digest(self.state), True
            self.entries = list(iter_metadata_publication_history(self.engine, self.metadata, self.state,
                store=self.store, policy=self.resources.policy, _boundary=self))
            self.guard.seal(); self.validate()
            return self
        except BaseException:
            self.close(); raise

    def load_parent(self, pointer):
        from .ultra_verified_store_source import UltraVerifiedStoreSource
        reader = self.scopes.enter_context(UltraVerifiedStoreSource(self.store,
            resources=self.resources.hooks(), retain=self.retain))
        self.readers.append(reader)
        return self.store.load(pointer, lazy=True, _verified_source=reader)

    def _hold_file(self, path, expected):
        from .ultra_whole_brain_catalog import _owned_fd, _identity
        from .ultra_parent_rebind import _file
        path = Path(path)
        try: name = path.relative_to(self.engine).as_posix()
        except ValueError as error: raise ValueError("metadata Stop ancestry file escapes its exact engine") from error
        before, digest = _file(path, expected=expected)
        self.guard.prepare(name)
        with _owned_fd(self.engine, name, before[2]) as descriptor:
            signature, actual = _identity(os.fstat(descriptor)), hashlib.sha256()
            while True:
                block = os.read(descriptor, 65536)
                if not block: break
                actual.update(block)
            if actual.hexdigest() != digest: raise ValueError("metadata Stop ancestry file changed before its held guard")
            self.guard.record(name, descriptor, signature, digest)

    def hold_execution(self, entry, receipt):
        from .connected_execution import execution_checkpoint_snapshot_entries
        from .ultra_connected_execution_files import _logical_engine_path
        source = _logical_engine_path(self.engine, entry["resumeEnginePath" if "resumeEnginePath" in entry else "sourceEnginePath"])
        checkpoint = entry["resumeCheckpointId" if "resumeEnginePath" in entry else "sourceCheckpointId"]
        sha = entry["resumeManifestSha256" if "resumeEnginePath" in entry else "sourceManifestSha256"]
        for _name, physical, digest in execution_checkpoint_snapshot_entries(source, brain_id=entry["parentId"],
                expected_id=checkpoint, expected_sha256=sha):
            self._hold_file(physical, digest)
        self._hold_file(self.engine / Path(*Path(receipt["resultPath"]).parts[1:]), receipt["resultSha256"])

    def validate(self):
        if not self.active or _tree_digest(self.state) != self.signature:
            raise ValueError("metadata-only ancestry lost its exact current typed host tree")
        self.guard.validate()
        for reader in self.readers: reader.validate()
        return True

    def close(self):
        try: self.scopes.close()
        finally:
            self.active = False
            self.entries.clear(); self.readers.clear()
            self.state = self.metadata = self.store = self.guard = None

    def __exit__(self, *_): self.close()


__all__ = ["iter_metadata_publication_history", "UltraMetadataHistoryBoundary", "selected_stop_manifest", "publication_result",
    "UltraMetadataReadCustody", "retry_metadata_read_retirements"]
