"""One-use, source-verified private native parent lifetime under shared RCC.

Only explicitly selected immutable Store generations and referenced runtime
files are copied. No parent directory is recursively cloned, no native owner
is renamed, and the original engine is never opened for writing. The common
complete loader still enforces the source-owned public tier readiness guard.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sqlite3
import threading

from .ultra_host_activity_state import canonical
from .ultra_complete_state import validate_parent, component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT
from .ultra_identity_provenance import IdentityProofBoundary, validate_provenance
from .ultra_parent_rebind import _Stage, _file, _close_stage, _stage_conversation
from .ultra_state_store import StatePointer, _safe_ancestors, _json

_KEY = object()


def _events_snapshot(stage):
    source = stage.source / "events.sqlite3"
    if not source.exists(): return
    original = []
    for suffix in ("", "-wal", "-shm", "-journal"):
        path = Path(str(source) + suffix)
        if path.exists() and suffix != "-shm": original.append((path, _file(path)))
    incoming = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
    target, outgoing, lease = stage.destination / "events.sqlite3", None, None
    try:
        incoming.execute("PRAGMA query_only=ON")
        size = int(incoming.execute("PRAGMA page_size").fetchone()[0]) * int(incoming.execute("PRAGMA page_count").fetchone()[0])
        lease = stage.resources.reserve_spill(size + 65536, "Ultra private parent's exact event history")
        lease.bind_path(target)
        outgoing = sqlite3.connect(str(target))
        incoming.backup(outgoing, pages=16)
        if outgoing.execute("PRAGMA quick_check").fetchone()[0] != "ok": raise ValueError("private native parent event history is corrupt")
        outgoing.close(); outgoing = None
        for path, (identity, sha) in original:
            if _file(path, expected=sha)[0] != identity: raise ValueError("native parent events changed while its private snapshot was copied")
            stage.sources[str(path)] = identity, sha
        lease.commit(path=target)
        stage.remember("events.sqlite3")
    finally:
        if outgoing is not None: outgoing.close()
        incoming.close()
        if lease is not None: stage.retain(lease)


class UltraPrivateParentSource:
    """Constructor-issued custody, never a caller `unpublished=True` claim."""
    def __init__(self, key, stage, metadata, pointer, source_sha, region_id):
        if key is not _KEY: raise ValueError("private parent custody must be issued by verified native staging")
        self._key, self._stage, self._thread = key, stage, threading.get_ident()
        self.metadata, self.pointer, self.source_sha256, self.region_id = metadata, pointer, source_sha, region_id
        self.source_engine, self.engine = stage.source, stage.destination
        self.parent_id, self.metadata_sha256, self.complete_pointer = metadata["brain_id"], source_sha, pointer.record()
        self.policy, self.storage_path = stage.resources.policy, stage.destination.parent
        self._metadata_digest = hashlib.sha256(canonical(metadata)).digest()
        self._identity = (region_id, stage.source, stage.destination, id(self.policy), metadata["brain_id"], source_sha, pointer)
        self.brain, self._loading, self._restored, self._transferred, self._closed = None, False, False, False, False
        self._immutable_source_custody, self._adopted_by, self._nested_copies = None, None, []
        self._proof_copies = []  # read-only identity evidence, not runtime parents
        self._delegation_restore_plan = None
        # Runtime SQLite and derived CURRENT may legitimately be rewritten by
        # actual restore. Immutable learned files, raw metadata, cursor and
        # source proofs still keep their exact copied seals.
        self._frozen = {name: descriptor for name, descriptor in stage.files.items()
            if name not in {"conversation.sqlite3", "events.sqlite3"} and not name.endswith(("/CURRENT", "/LOCK"))}

    def _require(self):
        if (self._key is not _KEY or self._closed or self._transferred or self._thread != threading.get_ident()
                or self._stage.destination != self.storage_path / "engine"):
            raise ValueError("private native parent source custody is closed, foreign, or already transferred")
        if ((self.region_id, self.source_engine, self.engine, id(self.policy), self.parent_id, self.source_sha256, self.pointer) != self._identity
                or self.metadata_sha256 != self.source_sha256 or self.complete_pointer != self.pointer.record()
                or hashlib.sha256(canonical(self.metadata)).digest() != self._metadata_digest):
            raise ValueError("private native parent metadata/identity custody was mutated")

    def validate(self):
        self._require()
        if self._immutable_source_custody is not None: self._immutable_source_custody.validate()
        for source in self._nested_copies: source.validate()
        for source in self._proof_copies: source.validate()
        for guard in self._stage._source_guards: guard.validate()
        for path, (identity, sha) in self._stage.sources.items():
            if _file(path, expected=sha)[0] != identity: raise ValueError("original native parent changed before private lifetime adoption")
        for name, descriptor in self._frozen.items():
            identity, _sha = _file(self._stage.destination / name, expected=descriptor["sha256"])
            if identity[2] != descriptor["bytes"]: raise ValueError("private native parent's selected immutable state changed")
        return True

    def validate_metadata_publication(self, publication):
        """Only an issued unloaded Stop may own the root conversation writer.

        Every immutable root/recursive child still uses its normal exact file
        proof. The one changing SQLite file is checked by the transaction's
        actual same-brain writer and its full source→one-row chained head.
        """
        from .ultra_connected_stop import _StopPublication
        if type(publication) is not _StopPublication:
            raise ValueError("immutable source cannot accept an arbitrary mutable-file exemption")
        publication.require_source(self); self._require()
        if self._immutable_source_custody is not None: self._immutable_source_custody.validate()
        for source in self._nested_copies: source.validate()
        for source in self._proof_copies: source.validate()
        for guard in self._stage._source_guards: guard.validate()
        conversation = self.engine / "conversation.sqlite3"
        for path, descriptor in self._stage.sources.items():
            if Path(path) == conversation:
                publication.validate_conversation_source(self, path, descriptor)
            elif _file(path, expected=descriptor[1])[0] != descriptor[0]:
                raise ValueError("immutable native Stop source changed before parent publication")
        if self.source_engine != self.engine or self._frozen:
            raise ValueError("metadata-only publication needs a read-only exact original source capability")
        return True

    def require_loader(self, storage_path, metadata):
        self._require()
        if (not self._loading or self._restored or Path(storage_path).resolve() != self.storage_path
                or metadata != self.metadata or validate_parent(metadata)[0] != self.pointer):
            raise ValueError("native parent loader needs its exact active staged source capability")
        self.validate()
        if metadata.get("ultra_execution_delegation") is not None:
            from .ultra_connected_restore import UltraConnectedRestorePlan
            if type(self._delegation_restore_plan) is not UltraConnectedRestorePlan:
                raise ValueError("delegated CURRENT requires its exact authenticated connected-root loader")
            self._delegation_restore_plan.require_delegated_child(self, metadata["ultra_execution_delegation"])
        return self.policy

    def require_plan(self, plan, brain_id, storage_path, config):
        self._require()
        if (not self._loading or self._restored or plan.parent_source is not self or plan.pointer != self.pointer
                or brain_id != self.metadata["brain_id"] or Path(storage_path).resolve() != self.storage_path
                or plan.config is not config or plan.engine_path != self._stage.destination):
            raise ValueError("native parent constructor cannot invent shared-policy restore custody")
        return self.policy

    def restore(self):
        self._require()
        if self.source_engine == self.engine:
            raise ValueError("immutable ORIGINAL custody is read-only and cannot host a runtime restore")
        if self._loading or self._restored: raise ValueError("private native parent can be restored only once")
        from .brain import AdaptiveBrain
        from .ultra_complete_state import load_complete_brain
        constructed = []
        self._loading = True
        try:
            self.validate()
            brain = load_complete_brain(AdaptiveBrain, self.storage_path, self.metadata,
                expected_brain_id=self.metadata["brain_id"], constructed=constructed, _private_parent_source=self)
            self.brain = brain
            if (brain.resource_policy is not self.policy or brain._ultra_native_host.resources.policy is not self.policy
                    or brain.__dict__.get("_ultra_private_parent_source") is not self
                    or Path(brain.engine_path) != self.engine or Path(brain.storage_path) != self.storage_path
                    or self.engine not in Path(brain._ultra_native_host.pool.root).parents):
                raise ValueError("restored native parent obtained an independent RCC allowance")
            self.validate()
            self._restored = True
            return self
        except BaseException as operation_error:
            if constructed:
                self.brain = constructed[0]
                try: self.brain.close(); self.brain = None
                except BaseException as cleanup:
                    cleanup.operation_error, cleanup.retirement_owner = operation_error, self
                    raise
            raise
        finally: self._loading = False

    @property
    def host(self):
        if not self._transferred: self._require()
        elif (self._closed or self._adopted_by is None or self._adopted_by._closed
                or self not in self._adopted_by._parent_shells):
            raise ValueError("transferred native parent is outside its exact connected lifetime")
        if not self._restored or self.brain is None: raise ValueError("native parent has no actual restored host")
        if self.brain.__dict__.get("_ultra_private_parent_source") is not self:
            raise ValueError("native parent host was not restored by its exact staged source loader")
        return self.brain._ultra_native_host

    @property
    def original_metadata(self):
        source = self._immutable_source_custody
        return self.metadata if source is None else source.metadata

    @property
    def original_metadata_sha256(self):
        source = self._immutable_source_custody
        return self.metadata_sha256 if source is None else source.metadata_sha256

    @property
    def original_engine(self):
        source = self._immutable_source_custody
        return self.source_engine if source is None else source.engine

    def snapshot_files(self):
        """Exact lazy read-only selected closure; no live tree or folder scan.

        Used by no-model identity staging. Values are source-relative path,
        exact physical source, bytes and full SHA. Caller must retain this
        capability and validate it again across its publication boundary.
        """
        self.validate()
        if self.source_engine != self.engine:
            raise ValueError("file-only snapshot inventory requires immutable original custody")
        for path, (identity, sha) in self._stage.sources.items():
            physical = Path(path)
            try: relative = physical.relative_to(self.engine).as_posix()
            except ValueError as error: raise ValueError("immutable source inventory escapes its exact owned engine") from error
            yield relative, physical, identity[2], sha
        # File-only pending DATA may have a genuinely retained backing on a
        # currently authorized drive. Its ORIGINAL census owns the read and
        # logical address; never bless an arbitrary external physical path.
        from .ultra_inherited_imagination_files import pending_imagination_snapshot_entries
        for census in self.__dict__.get("_inherited_imagination_data_censuses", {}).values():
            for relative, physical, size, sha in pending_imagination_snapshot_entries(self, census.attempt):
                if physical != self.engine / relative:
                    yield relative, physical, size, sha
        for child in self._nested_copies:
            prefix = child.engine.relative_to(self.engine).as_posix()
            for relative, physical, size, sha in child.snapshot_files():
                yield prefix + "/" + relative, physical, size, sha
        for child in self._proof_copies:
            prefix = child.engine.relative_to(self.engine).as_posix()
            for relative, physical, size, sha in child.snapshot_files():
                yield prefix + "/" + relative, physical, size, sha

    def generated_snapshot_files(self):
        """Derived snapshot DATA only; materialize in the NEW local target."""
        self.validate()
        if self.source_engine != self.engine:
            raise ValueError("generated DATA inventory needs its original immutable source")
        from .ultra_inherited_imagination_files import pending_imagination_generated_entries
        yield from pending_imagination_generated_entries(self)
        for child in (*self._nested_copies, *self._proof_copies):
            prefix = child.engine.relative_to(self.engine).as_posix()
            for relative, data, sha in child.generated_snapshot_files():
                yield prefix + "/" + relative, data, sha

    def close(self):
        if self._closed: return
        try:
            if self.brain is not None:
                self.brain.close(); self.brain = None
            _close_stage(self._stage)
            if self._immutable_source_custody is not None:
                self._immutable_source_custody.close(); self._immutable_source_custody = None
            while self._nested_copies:
                self._nested_copies[-1].close(); self._nested_copies.pop()
            while self._proof_copies:
                self._proof_copies[-1].close(); self._proof_copies.pop()
            self._closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise


def stage_private_parent_source(source_engine, destination_storage, region_id, *, policy):
    """Issue exact isolated selected source state, without loading any model."""
    if type(region_id) is not str or not region_id or "\0" in region_id or len(region_id.encode("utf-8")) > 4096:
        raise ValueError("private parent needs a bounded explicit original region identity")
    source, storage = _safe_ancestors(source_engine), Path(destination_storage).absolute()
    _safe_ancestors(storage.parent)
    if source == storage or source in storage.parents or storage in source.parents: raise ValueError("private native parent must be isolated from its original source")
    head_identity, source_sha = _file(source / "brain.json")
    from .ultra_host_resources import UltraHostResources
    admission = UltraHostResources(policy)
    try:
        with admission.reserve_ram(head_identity[2] * 40 + 65536, "Ultra private parent source metadata"):
            metadata = _json((source / "brain.json").read_bytes(), 128)
            pointer, body = validate_parent(metadata)
        if (metadata.get("config") or {}).get("hardware_tier") != "ultra-workstation": raise ValueError("mixed native16/native26 parents require an explicit migration, not reinterpretation")
        if metadata.get("connected_regions") is not None and metadata.get("ultra_connected") is None:
            raise ValueError("nested native parent lacks its explicit recursive complete component header")
        if metadata.get("ultra_connected") is not None:
            from .ultra_connected_complete_header import validate_connected_complete_header
            validate_connected_complete_header(metadata["ultra_connected"], metadata=metadata)
    finally: admission.close()
    storage.mkdir(mode=0o700)
    engine = storage / "engine"; engine.mkdir(mode=0o700)
    stage = _Stage(source, engine, policy)
    stage.sources[str(source / "brain.json")] = head_identity, source_sha
    nested, proof_copies = [], []
    try:
        _host, state, host_manifest = stage.source_store("ultra-state/host", pointer)
        if state.get("metadata") != body or state.get("brainId") != metadata["brain_id"] or state.get("revision") != pointer.revision:
            raise ValueError("private source parent Store does not match its authoritative metadata")
        if metadata.get("ultraMetadataPublication") is not None:
            from .ultra_metadata_history import UltraMetadataHistoryBoundary
            history = stage._source_scopes.enter_context(UltraMetadataHistoryBoundary(source, metadata, state,
                store=_host, resources=stage.resources, retain=stage.retain))
            stage._source_guards.append(history)
            for header, _previous in history.entries:
                selected = StatePointer.from_record(header["pointer"])
                _store, _value, manifest = stage.source_store("ultra-state/host", selected)
                stage.copy_store("ultra-state/host", selected, manifest)
        # Ancestors are immutable closure, not the selected convenience head.
        # Install the exact current pointer last, even if attempts left gaps.
        stage.copy_store("ultra-state/host", pointer, host_manifest)
        for relative, selected in (("ultra-state/neural", component_pointer(body["mutable_state"], NEURAL_COMPONENT)),
                ("ultra-state/memory", component_pointer(body["substrate"]["persistence"], MEMORY_COMPONENT))):
            _store, _value, manifest = stage.source_store(relative, selected)
            stage.copy_store(relative, selected, manifest)
        head = metadata.get("ultra_refinement_head")
        if head is not None:
            from .ultra_refinement_host import validate_refinement_head, refinement_store_path
            validate_refinement_head(head)
            relative = refinement_store_path(head)
            for name in ("evidence", "before", "after"):
                selected = StatePointer.from_record(head[name])
                _store, _value, manifest = stage.source_store(relative, selected)
                stage.copy_store(relative, selected, manifest)
        proofs = stage._source_scopes.enter_context(IdentityProofBoundary(source, metadata, resources=stage.resources, retain=stage.retain))
        stage._source_guards.append(proofs)
        provenance = validate_provenance(metadata)
        if provenance is not None:
            for reference in provenance["proofs"]: stage.copy(source / reference["path"], reference["path"], expected=reference["sha256"])
        from .connected_execution import execution_checkpoint_snapshot_entries
        for relative, path, sha in execution_checkpoint_snapshot_entries(source, brain_id=metadata["brain_id"]):
            stage.copy(path, relative, expected=sha)
        from .idle_speech import idle_speech_snapshot_entries
        for relative, path, sha in idle_speech_snapshot_entries(source, metadata):
            stage.copy(path, relative, expected=sha)
        from .whole_brain_catalog import iter_catalog_files, iter_catalog_lineage_files
        for iterator in (iter_catalog_files, iter_catalog_lineage_files):
            for relative, _size, sha in iterator(source, metadata, admit=stage.admit_catalog):
                if relative not in stage.files: stage.copy(source / relative, relative, expected=sha)
        _stage_conversation(stage, metadata, metadata["brain_id"])
        _events_snapshot(stage)
        from .ultra_metadata_identity import validate_metadata_identity_provenance, validate_proof_source
        identity = validate_metadata_identity_provenance(metadata)
        if identity is not None:
            for reference in identity["proofs"]:
                relative = reference["enginePath"]
                target = engine / relative
                target.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                copied = stage_private_parent_source(source / relative, target.parent,
                    "metadata-identity:" + reference["sourceBrainId"], policy=policy)
                proof_copies.append(copied)
                # Re-open only to validate this immutable selected evidence;
                # the writable stage capability never becomes model custody.
                checked = _open_immutable_parent_source(copied.engine, "metadata-proof-copy", policy=policy)
                stage.retain(checked, "close")
                validate_proof_source(metadata, reference, checked)
        if metadata.get("ultra_connected") is not None:
            for component in metadata["ultra_connected"]["parents"]:
                for role, header_field, hash_field in (("source", "sourceOriginalParent", "sourceMetadataSha256"),
                        ("current", "currentParent", "currentMetadataSha256")):
                    relative = component[role + "EnginePath"]
                    target = engine / relative
                    target.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    child = stage_private_parent_source(source / relative, target.parent, component["regionId"], policy=policy)
                    nested.append(child)
                    if child.metadata_sha256 != component[hash_field] or child.metadata["ultra_state"] != component[header_field]:
                        raise ValueError("recursive native source/current component differs from its exact complete parent header")
            from .connected_execution import validated_connected_executions
            if validated_connected_executions(metadata.get("connected_executions"))["entries"]:
                # Root completion/result files are not part of a child's
                # selected Store closure. Close the exact queue-owned files
                # using read-only source custody, never a folder inventory.
                original = _open_immutable_parent_source(source, region_id, policy=policy)
                stage.retain(original, "close")
                stage._source_guards.append(original)
                from .ultra_connected_execution_files import native_connected_execution_snapshot_entries
                from .ultra_inherited_imagination_files import pending_imagination_file_census
                for relative, physical, size, digest in native_connected_execution_snapshot_entries(original):
                    target = engine / relative
                    if target.exists():
                        # SQLite backup preserves the exact chained rows but
                        # may change database header bytes. Only the already
                        # issued typed child copy may witness that difference;
                        # never overwrite it with the ORIGINAL raw SQL file.
                        copies = list(nested)
                        sql_copy = None
                        while copies:
                            copied = copies.pop(); copies.extend(copied._nested_copies)
                            if target.parent == copied.engine and target.name in {"conversation.sqlite3", "events.sqlite3"}:
                                sql_copy = copied._stage.files.get(target.name)
                                if sql_copy is None: raise ValueError("private SQL copy lost its exact staged file custody")
                                copied._stage.validate_sources()
                                break
                        if sql_copy is not None:
                            stage.remember(relative, expected=sql_copy["sha256"])
                            continue
                        if _file(target, expected=digest)[0][2] != size:
                            raise ValueError("selected native execution file differs from its exact copied source: " + relative)
                    else:
                        stage.copy(physical, relative, expected=digest,
                            pending_census=pending_imagination_file_census(original, physical))
                for relative, data, digest in original.generated_snapshot_files():
                    target = engine / relative
                    if target.exists(): stage.remember(relative, expected=digest)
                    else: stage.write(relative, data)
        stage.copy(source / "brain.json", "brain.json", expected=source_sha)
        stage.validate_sources()
        result = UltraPrivateParentSource(_KEY, stage, metadata, pointer, source_sha, region_id)
        result._nested_copies = nested
        result._proof_copies = proof_copies
        result.validate()
        return result
    except BaseException:
        for child in (*reversed(nested), *reversed(proof_copies)): stage.retain(child, "close")
        _close_stage(stage)
        raise


def adopt_private_parent_shells(connected_host, sources):
    """One callback-free publication of exact verified child brain lifetimes."""
    from .ultra_connected_host import UltraConnectedBrainHost
    sources = tuple(sources)
    if (type(connected_host) is not UltraConnectedBrainHost or connected_host._closed or connected_host._parent_shells
            or len(sources) != len(connected_host.parent_hosts) or len({id(value) for value in sources}) != len(sources)):
        raise ValueError("native connected host needs untouched one-time private parent custody")
    for source, host, parent in zip(sources, connected_host.parent_hosts, connected_host.result.parents):
        if (type(source) is not UltraPrivateParentSource or source.host is not host or source.policy is not connected_host.resources.policy
                or source.region_id != parent.component.region_id or source.original_metadata_sha256 != parent.component.complete_sha256
                or parent.component.result is not host.result):
            raise ValueError("native connected lifetime differs from its actual verified source component")
        source.validate()
    connected_host._parent_shells = sources
    for source in sources: source._transferred, source._adopted_by = True, connected_host


def stage_connected_parent_source(source_engine, global_engine, region_id, *, policy):
    """Keep immutable original source separate from the actual private runtime.

    A later complete2 publication installs current checkpoints in immutable
    generation paths. Neither this original source nor a globally referenced
    current generation is overwritten by private runtime learning/checkpoint.
    """
    from .ultra_connected_complete_header import component_engine_path
    global_engine = _safe_ancestors(global_engine)
    original_engine = global_engine / component_engine_path(region_id, "source")
    original_engine.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    immutable = stage_private_parent_source(source_engine, original_engine.parent, region_id, policy=policy)
    try:
        current = stage_private_parent_source(immutable.engine, original_engine.parent.parent / "live", region_id, policy=policy)
        current._immutable_source_custody = immutable
        return current
    except BaseException:
        immutable.close()
        raise


def _open_immutable_parent_source(source_engine, region_id, *, policy):
    """Read-only custody of an already selected ORIGINAL complete snapshot.

    Issued only by the recursive saved-parent loader. Unlike a runtime stage,
    no owner/CURRENT/SQL file is created or repaired in this original tree.
    Every retained path is selected by the exact parent, never a folder walk.
    """
    source = _safe_ancestors(source_engine)
    identity, sha = _file(source / "brain.json")
    stage = _Stage(source, source, policy)
    nested, proof_copies = [], []
    try:
        with stage.resources.reserve_ram(identity[2] * 40 + 65536, "Ultra immutable original source metadata"):
            metadata = _json((source / "brain.json").read_bytes(), 128)
            pointer, body = validate_parent(metadata)
        stage.sources[str(source / "brain.json")] = identity, sha
        selections = [("ultra-state/host", pointer),
            ("ultra-state/neural", component_pointer(body["mutable_state"], NEURAL_COMPONENT)),
            ("ultra-state/memory", component_pointer(body["substrate"]["persistence"], MEMORY_COMPONENT))]
        if metadata.get("ultraMetadataPublication") is not None:
            from .ultra_metadata_history import UltraMetadataHistoryBoundary
            history_store, history_state, _manifest = stage.source_store("ultra-state/host", pointer)
            history = stage._source_scopes.enter_context(UltraMetadataHistoryBoundary(source, metadata, history_state,
                store=history_store, resources=stage.resources, retain=stage.retain))
            stage._source_guards.append(history)
            selections.extend(("ultra-state/host", StatePointer.from_record(header["pointer"]))
                for header, _state in history.entries)
        if metadata.get("ultra_refinement_head") is not None:
            from .ultra_refinement_host import validate_refinement_head, refinement_store_path
            head = validate_refinement_head(metadata["ultra_refinement_head"])
            relative = refinement_store_path(head)
            selections.extend((relative, StatePointer.from_record(head[name])) for name in ("evidence", "before", "after"))
        for relative, selected in selections:
            _store, value, manifest = stage.source_store(relative, selected)
            if relative == "ultra-state/host" and selected == pointer and (value.get("metadata") != body or value.get("revision") != pointer.revision):
                raise ValueError("immutable original source lost its exact complete parent")
            names = [relative + "/OWNER.json", *(relative + "/" + selected.generation + "/" + name
                for name in ("generation.json", "manifest.json"))]
            names.extend(relative + "/" + selected.generation + "/blobs/" + blob["sha256"] + ".bin" for blob in manifest["blobs"])
            for name in names:
                expected = selected.manifest_sha256 if name.endswith("/manifest.json") else (
                    Path(name).stem if "/blobs/" in name else None)
                before, digest = _file(source / name, expected=expected)
                stage.sources[str(source / name)] = before, digest
        proofs = stage._source_scopes.enter_context(IdentityProofBoundary(source, metadata, resources=stage.resources, retain=stage.retain))
        stage._source_guards.append(proofs)
        from .connected_execution import execution_checkpoint_snapshot_entries
        from .whole_brain_catalog import iter_catalog_files, iter_catalog_lineage_files
        def remember_source(path, expected=None):
            lease = stage.resources.hooks().acquire(1024 + len(str(path)) * 8, "Ultra immutable source file custody")
            stage.retain(lease)
            before, digest = _file(path, expected=expected)
            stage.sources[str(path)] = before, digest
        provenance = validate_provenance(metadata)
        if provenance is not None:
            for reference in provenance["proofs"]: remember_source(source / reference["path"], reference["sha256"])
        for _name, path, expected in execution_checkpoint_snapshot_entries(source, brain_id=metadata["brain_id"]):
            remember_source(path, expected)
        from .idle_speech import idle_speech_snapshot_entries
        for _name, path, expected in idle_speech_snapshot_entries(source, metadata):
            remember_source(path, expected)
        for iterator in (iter_catalog_files, iter_catalog_lineage_files):
            for name, _size, digest in iterator(source, metadata, admit=stage.admit_catalog):
                remember_source(source / name, digest)
        for name in ("conversation.sqlite3", "events.sqlite3"):
            path = source / name
            if path.exists(): remember_source(path)
            elif name == "conversation.sqlite3" and metadata.get("conversation") is not None:
                raise ValueError("immutable original source lost its retained conversation")
        if metadata.get("ultra_connected") is not None:
            from .ultra_connected_complete_header import validate_connected_complete_header
            header = validate_connected_complete_header(metadata["ultra_connected"], metadata=metadata)
            for component in header["parents"]:
                for role, parent_field, digest_field in (("source", "sourceOriginalParent", "sourceMetadataSha256"),
                        ("current", "currentParent", "currentMetadataSha256")):
                    child = _open_immutable_parent_source(source / component[role + "EnginePath"], component["regionId"], policy=policy)
                    nested.append(child)
                    if child.metadata_sha256 != component[digest_field] or child.metadata["ultra_state"] != component[parent_field]:
                        raise ValueError("recursive immutable original source differs from its exact component binding")
        stage.validate_sources()
        result = UltraPrivateParentSource(_KEY, stage, metadata, pointer, sha, region_id)
        result._nested_copies = nested
        result._proof_copies = proof_copies
        result._read_only_original = True
        from .ultra_metadata_identity import validate_metadata_identity_provenance, validate_proof_source
        identity = validate_metadata_identity_provenance(metadata)
        if identity is not None:
            for reference in identity["proofs"]:
                proof = _open_immutable_parent_source(source / reference["enginePath"],
                    "metadata-identity:" + reference["sourceBrainId"], policy=policy)
                proof_copies.append(proof)
                validate_proof_source(metadata, reference, proof)
        if metadata.get("ultra_connected") is not None:
            from .connected_execution import validated_connected_executions
            if validated_connected_executions(metadata.get("connected_executions"))["entries"]:
                from .ultra_connected_execution_files import native_connected_execution_snapshot_entries
                from .ultra_inherited_imagination_files import pending_imagination_file_census
                for _relative, physical, _size, digest in native_connected_execution_snapshot_entries(result):
                    if str(physical) not in stage.sources and not any(child.engine in physical.parents for child in nested):
                        census = pending_imagination_file_census(result, physical)
                        if census is None:
                            if source not in physical.parents:
                                raise ValueError("immutable source cannot invent external pending DATA custody")
                            remember_source(physical, digest)
        result.validate()
        return result
    except BaseException:
        for child in (*reversed(nested), *reversed(proof_copies)): stage.retain(child, "close")
        _close_stage(stage)
        raise


def restore_connected_parent_source(global_engine, component, *, policy, _restore_plan=None):
    """Keep saved ORIGINAL immutable and restore only CURRENT into private RAM."""
    from .ultra_connected_complete_header import component_engine_path
    engine = _safe_ancestors(global_engine)
    original_path = engine / component_engine_path(component["regionId"], "source")
    immutable = _open_immutable_parent_source(original_path, component["regionId"], policy=policy)
    current = None
    try:
        if (immutable.metadata_sha256 != component["sourceMetadataSha256"]
                or immutable.metadata["ultra_state"] != component["sourceOriginalParent"]):
            raise ValueError("saved original source differs from its exact complete2 component")
        current_path = engine / component_engine_path(component["regionId"], "current", component["currentParent"]["pointer"]["generation"])
        # A previous failed/restored private runtime never becomes authority.
        # Choose a fresh owned cache path while preserving source/current paths.
        import uuid
        runtime = original_path.parent.parent / ("live-restore-" + uuid.uuid4().hex)
        current = stage_private_parent_source(current_path, runtime, component["regionId"], policy=policy)
        if (current.metadata_sha256 != component["currentMetadataSha256"]
                or current.metadata["ultra_state"] != component["currentParent"]
                or current.parent_id != component["currentBrainId"] or current.parent_id != immutable.parent_id):
            raise ValueError("saved current source differs from its exact complete2 component")
        current._immutable_source_custody = immutable
        current._delegation_restore_plan = _restore_plan
        current.restore()
        current._delegation_restore_plan = None
        return current
    except BaseException:
        if current is not None: current.close()
        else: immutable.close()
        raise


__all__ = ["UltraPrivateParentSource", "stage_private_parent_source", "stage_connected_parent_source", "adopt_private_parent_shells"]
