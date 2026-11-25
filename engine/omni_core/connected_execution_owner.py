"""Borrow an existing registered native region; never construct another brain.

Only temporary owner metadata and private writable SQLite activity are copied.
Packed cortical/router owners remain the identical objects registered inside
the connected decoder. The outer queue owns persistence and action identity.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing, contextmanager
from contextvars import ContextVar
import hashlib
import json
import sys
import threading
from types import MethodType
import weakref

import torch

from .bounded_tensor_io import BoundedTensorFile
from .config import OmniConfig
from .conversation_ledger import NeuralConversationLedger
from .memory_lifecycle import OrganicMemoryLifecycle
from .offload import DurableReplayBuffer, PagedWorkingMemory, ResourcePolicy
from .persistence import atomic_write_json, read_json
from .recent_token_activity import RecentTokenActivity

_BORROWED = weakref.WeakSet()
_STANDARD_BINDINGS = weakref.WeakSet()
_STANDARD_LOADS = weakref.WeakSet()
_STANDARD_LOADED = weakref.WeakSet()
_STANDARD_WARMS = weakref.WeakSet()
_STANDARD_KEY = object()
_STANDARD_CONTEXT = ContextVar("connected_standard_original_source", default=None)
_STANDARD_RAM_SOURCE = ResourcePolicy.reserve_ram


def _source_sha(value):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        digest.update(part.encode())
    return digest.hexdigest()


def _known_standard_ram_refusal(policy, error):
    from .offload import ResourcePolicy, NeuralStateResourcePause
    if type(policy) is not ResourcePolicy or type(error) is not NeuralStateResourcePause: return False
    trace = error.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        if (frame.f_code is ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is policy
                and "lease" not in frame.f_locals and type(frame.f_locals.get("status")) is dict
                and type(error.status) is dict and error.status == frame.f_locals["status"]
                and error.status.get("memoryPressure") is True):
            return True
        trace = trace.tb_next
    return False


class StandardInheritedSourceBinding:
    """Proof over the EXISTING borrowed owner; never a Source/model wrapper.

    Before the actual Store acknowledgement only exact activity reconstruction
    may use local routes. This object owns no neural bytes, optimizer, journal
    or copied sensory weakrefs. Historical Root-committed credit is a distinct
    selected-participant receipt and survives this temporary view's close.
    """
    def __init__(self, key, owner, session, store, manifest):
        if key is not _STANDARD_KEY or owner not in _BORROWED:
            raise ValueError("Standard original-source binding needs its actual borrowed owner")
        self.owner, self.session, self.store = owner, session, store
        self.root, self.brain = owner.root, owner.brain
        self.region, self.memory, self.nested = owner.region, owner.memory, owner.nested
        self.decoder, self.hub, self.policy = self.brain.decoder, self.brain.modalities, self.root.resource_policy
        self.path, self.author, self.turn = tuple(session.entry["regionPath"]), session.entry["parentId"], session.original_turn_id
        self.manifest_sha, self.checkpoint = _source_sha(manifest), manifest["checkpointId"]
        self.source_binding_id, self.source_metadata_sha = manifest["bindingId"], _source_sha(owner.saved)
        self.thread, self.closed, self.acknowledgement, self._restoring = threading.get_ident(), False, None, False
        self.retired = False
        self.token = None
        _STANDARD_BINDINGS.add(self)
        self.require_registered()

    def require_registered(self):
        owner, session = self.owner, self.session
        if (self not in _STANDARD_BINDINGS or self.closed or self.thread != threading.get_ident()
                or owner not in _BORROWED or owner.closed or session.closed or session.owner is not owner
                or session.root is not self.root or session.brain is not self.brain
                or owner.brain is not self.brain or owner.root is not self.root
                or self.brain.brain_id != self.author or self.brain.decoder is not self.decoder
                or self.brain.modalities is not self.hub or self.root.resource_policy is not self.policy
                or self.brain.resource_policy is not self.policy
                or self.root.__dict__.get("_connected_execution_active") != session.entry["id"]
                or tuple(session.entry["regionPath"]) != self.path or session.entry["parentId"] != self.author
                or _source_sha(owner.saved) != self.source_metadata_sha
                or registered_owner(self.root, self.path) != (self.region, self.memory, self.nested)):
            raise ValueError("Standard inherited binding lost its original registered source owner")
        return self

    def require_restore(self, store, brain, manifest):
        self.require_registered()
        if (store is not self.store or brain is not self.brain or store.brain_id != self.author
                or _source_sha(manifest) != self.manifest_sha or manifest["checkpointId"] != self.checkpoint
                or manifest["bindingId"] != self.source_binding_id or manifest["frontier"]["turnId"] != self.turn
                or manifest["backend"] != str(self.brain.device)):
            raise ValueError("Standard inherited Store restore changed its actual original selection")

    @contextmanager
    def restore_routes(self, store, brain, manifest):
        from .execution_checkpoint import ExecutionCheckpointStore
        caller = sys._getframe(2)  # contextmanager generator entered by __enter__
        while caller is not None and caller.f_code is not ExecutionCheckpointStore.restore.__code__: caller = caller.f_back
        if caller is None or caller.f_locals.get("self") is not store:
            raise ValueError("staged Standard routes belong only to the actual Store restore frame")
        self.require_restore(store, brain, manifest)
        if self._restoring: raise RuntimeError("Standard inherited restore cannot reenter")
        self._restoring = True
        try: yield
        finally: self._restoring = False

    def acknowledge_restore(self, acknowledgement):
        from .execution_checkpoint import require_standard_restore_acknowledgement
        require_standard_restore_acknowledgement(acknowledgement, self)
        if self.acknowledgement is not None: raise RuntimeError("Standard inherited source already has its genuine Store acknowledgement")
        self.acknowledgement = acknowledgement

    def require_live(self):
        self.require_registered()
        if self.acknowledgement is None or self._restoring:
            raise ValueError("Standard inherited generation waits for its actual complete Store acknowledgement")
        from .execution_checkpoint import require_standard_restore_acknowledgement
        require_standard_restore_acknowledgement(self.acknowledgement, self, bound=True)
        return self

    def require_routes(self):
        self.require_registered()
        if not self._restoring: self.require_live()
        return self

    def activate(self):
        self.require_registered()
        if self.token is not None or _STANDARD_CONTEXT.get() is not None:
            raise RuntimeError("Standard original-source contexts cannot overlap")
        self.token = _STANDARD_CONTEXT.set(self)

    def close(self):
        if getattr(self, "retired", False): return
        self.closed = True  # revoke source/generation, NOT resource cleanup
        if self.token is not None:
            _STANDARD_CONTEXT.reset(self.token); self.token = None
        acknowledgement = getattr(self, "acknowledgement", None)
        if acknowledgement is not None: acknowledgement.close_untransferred()
        self.retired = True

    def transfer_restored(self, manifest, payload, reader):
        self.require_live()
        value = self.acknowledgement
        if value.manifest is not manifest or value.payload is not payload or value.reader is not reader:
            raise ValueError("Standard session did not receive its exact genuine Store return")
        value.transferred = True


def current_standard_source(decoder):
    value = _STANDARD_CONTEXT.get()
    if value is None: return None
    if type(value) is not StandardInheritedSourceBinding or value not in _STANDARD_BINDINGS:
        raise ValueError("foreign Standard original-source context")
    if not any(node is decoder for node in value.decoder.modules()): return None
    value.require_registered()
    return value


def require_not_borrowed_standard_learner(brain):
    """A closed ContextVar cannot turn an EXISTING borrowed view into a Brain."""
    owner = brain.__dict__.get("_standard_inherited_borrowed_owner")
    if owner is None: return
    if type(owner) is not BorrowedRegionalOwner or owner not in _BORROWED or owner.brain is not brain:
        raise ValueError("Standard learner received a foreign/copied original borrowed-owner marker")
    raise ValueError("original borrowed Standard view cannot create a second learner; current Root journal owns credit")


def require_selected_participant(root, selection):
    """Return the SAME privately issued backend membership receipt.

    Membership/provenance is not a SourceSnapshot, a compute permission or a
    mutation journal. In particular, a saved descriptor/FILE acknowledgement
    cannot enter this closed union; the backend must have issued its actual
    LIVE Root-committed receipt under its genuine publication boundary.
    """
    from .standard_connected_learning import (StandardInheritedSelectedParticipant,
        require_standard_selected_participant)
    if type(selection) is StandardInheritedSelectedParticipant:
        return require_standard_selected_participant(root, selection)
    from .ultra_inherited_binding import UltraInheritedSelectedParticipant, require_ultra_selected_participant
    if type(selection) is UltraInheritedSelectedParticipant:
        return require_ultra_selected_participant(root, selection)
    raise TypeError("selected participant requires its actual privately issued Standard/Ultra LIVE receipt")


class StandardLoadedParticipantAcknowledgement:
    """REAL reconstruction/assembler FILE fact, never a Source grant.

    The final _load_impl frame or an exact preallocated actual-assembler FILE
    observer issues this one lazy index lifetime. Its bounded original metadata
    descriptor stays pinned; no saved flag/manual host can issue membership.
    """
    def __init__(self, key, root, metadata, *, _warm_publication=None):
        if key is not _STANDARD_KEY: raise TypeError("Standard loaded membership has no public/serialized issuer")
        self.warm_publication = _warm_publication
        self.root, self.metadata = root, metadata
        self.connected, self.decoder, self.policy, self.backend = root._connected_regions, root.decoder, root.resource_policy, root.device
        self.ledger, self.owner_id = self.policy.shared_ledger, self.policy.shared_resource_owner_id
        self.lower_reserve = self.ledger.reserve.__func__
        self.modules = tuple(getattr(root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))
        self.thread, self.active, self.closed = threading.get_ident(), True, False
        self.reservation_pending, self.reservation_error = False, None
        self.lease = self.descriptor = self.directory = self.identity = self.directory_identity = self.raw_sha = None
        self.index_descriptor = self.index_identity = self.index_sha = None
        self.original_metadata = metadata
        self.lock, self.query_thread = threading.RLock(), None
        self.metadata_sha, self.head = _source_sha(metadata), metadata.get("conversation")
        self.reads = []
        _STANDARD_LOADS.add(self)
        # Instance-owned immutable original capture. A global weak-key value
        # holding Root could reach its own key through Root's live index slot.
        self._record = (root, self.connected, self.decoder, self.policy, self.backend, self.modules,
            self.ledger, self.owner_id, self.lower_reserve, self.metadata_sha, self.thread, self.warm_publication)
        self._bound_record = None

    def require(self):
        from .brain import AdaptiveBrain
        from .full_merge import LoadedConnectedRegions
        bound = self in _STANDARD_LOADED
        if (type(self) is not StandardLoadedParticipantAcknowledgement or self not in _STANDARD_LOADS
                or self.closed or not bound and (not self.active or self.thread != threading.get_ident())
                or bound and self.query_thread is not None and self.query_thread != threading.get_ident()
                or type(self.root) is not AdaptiveBrain or type(self.connected) is not LoadedConnectedRegions
                or self.root.__dict__.get("_standard_participant_load_acknowledgement") is not self
                or self.root._connected_regions is not self.connected or self.root.decoder is not self.decoder
                or self.root.resource_policy is not self.policy or self.root.device != self.backend
                or type(self.policy) is not ResourcePolicy or self.policy.shared_ledger is not self.ledger
                or self.policy.shared_resource_owner_id != self.owner_id
                or getattr(self.policy.reserve_ram, "__self__", None) is not self.policy
                or getattr(self.policy.reserve_ram, "__func__", None) is not _STANDARD_RAM_SOURCE
                or getattr(self.ledger.reserve, "__self__", None) is not self.ledger
                or getattr(self.ledger.reserve, "__func__", None) is not self.lower_reserve
                or self._record != (self.root, self.connected, self.decoder, self.policy, self.backend,
                    self.modules, self.ledger, self.owner_id, self.lower_reserve, self.metadata_sha, self.thread, self.warm_publication)
                or self.modules != tuple(getattr(self.root, name) for name in
                    ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))
                or _source_sha(self.metadata) != self.metadata_sha
                or not bound and _source_sha(self.connected.descriptor) != _source_sha(self.metadata.get("connected_regions"))):
            raise ValueError("Standard loaded provenance lost its actual successful loader/registered roles")
        if bound:
            if self._bound_record != (self.root, self.connected, self.decoder, self.policy, self.backend,
                    self.modules, self.metadata_sha, self.identity, self.raw_sha, self.index_identity, self.index_sha,
                    _source_sha(self.head)):
                raise ValueError("Standard loaded index changed its privately acknowledged original roles/FILE prefix")
            return self
        if self.warm_publication is not None:
            self.warm_publication.require_index_issuer(self)
            return self
        caller = sys._getframe(1)
        code = AdaptiveBrain._load_impl.__func__.__code__
        while caller is not None and caller.f_code is not code: caller = caller.f_back
        if (caller is None or caller.f_locals.get("cls") is not AdaptiveBrain
                or caller.f_locals.get("brain") is not self.root or caller.f_locals.get("metadata") is not self.original_metadata):
            raise ValueError("Standard loaded provenance is outside the actual completed loader frame")
        return self

    @staticmethod
    def _identity(value):
        return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns

    def _file_sha(self):
        digest = hashlib.sha256()
        os.lseek(self.descriptor, 0, os.SEEK_SET)
        while True:
            block = os.read(self.descriptor, 65536)
            if not block: break
            digest.update(block)
        os.lseek(self.descriptor, 0, os.SEEK_SET)
        return digest.hexdigest()

    def prepare(self):
        import stat
        self.require()
        engine = Path(self.root.engine_path).absolute()
        for path in (*reversed(engine.parents), engine):
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise ValueError("Standard loaded provenance cannot follow a metadata directory link")
        size = (engine / "brain.json").lstat().st_size
        self.reservation_pending = True
        try:
            self.lease = self.policy.reserve_ram(262144 + 32 * size,
                "Standard successful-load original metadata FD/canonical and ledger provenance")
            self.reservation_pending = False
        except BaseException as error:
            self.reservation_error = error
            if _known_standard_ram_refusal(self.policy, error): self.reservation_pending = False
            raise
        self.require()
        self.directory = os.open(engine, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
        info = os.fstat(self.directory)
        self.directory_identity = info.st_dev, info.st_ino, info.st_mode
        self.descriptor = os.open("brain.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=self.directory)
        before = os.fstat(self.descriptor)
        named = os.stat("brain.json", dir_fd=self.directory, follow_symlinks=False)
        if (not stat.S_ISREG(before.st_mode) or before.st_size > size or self._identity(before) != self._identity(named)):
            raise ValueError("Standard actual loaded selector changed before original FD authentication")
        self.identity = self._identity(before)
        self.raw_sha = self._file_sha()
        with os.fdopen(os.dup(self.descriptor), "r", encoding="utf-8") as incoming:
            selected = json.load(incoming)
        if _source_sha(selected) != self.metadata_sha or selected.get("brain_id") != self.root.brain_id:
            raise ValueError("Standard loaded roles are not bound to their exact original selected metadata bytes")
        self.metadata, self.head = selected, selected.get("conversation")  # de-aliased FILE DATA, not live Root containers
        if selected.get("connected_runtime_adoption") is not None:
            self.index_descriptor = os.open("connected-runtime.sqlite3", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=self.directory)
            index_info = os.fstat(self.index_descriptor)
            if not stat.S_ISREG(index_info.st_mode): raise ValueError("Standard selected provenance index is not a regular file")
            self.index_identity = self._identity(index_info)
            self.index_sha = self._index_sha()
        self.validate_files()
        from .conversation_ledger import ZERO_HASH
        self.root.conversation.integrity()
        head = self.head
        if type(head) is not dict or type(head.get("headSequence")) is not int or head["headSequence"] < 0:
            raise ValueError("Standard loaded provenance has no original selected ledger prefix")
        row = self.root.conversation.connection.execute("SELECT row_sha256 FROM entries WHERE sequence=?", (head["headSequence"],)).fetchone()
        if not (head["headSequence"] == 0 and head.get("headSha256") == ZERO_HASH
                or row is not None and row[0] == head.get("headSha256")):
            raise ValueError("Standard loaded participants do not have the original selected exact ledger head")

    def validate_files(self):
        import stat
        self.require()
        engine = Path(self.root.engine_path).absolute()
        for path in (*reversed(engine.parents), engine):
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise ValueError("Standard loaded provenance cannot follow a replaced directory link")
        directory, named_directory = os.fstat(self.directory), engine.lstat()
        expected = self.directory_identity
        actual_identity = self._identity(os.fstat(self.descriptor))
        # A later genuine atomic Save may unlink this ALREADY acknowledged
        # original metadata inode (changing only ctime/link count). Its pinned
        # dev/ino/type/size/mtime AND exact raw bytes still prove the old FILE
        # fact; the new named parent is never used as a fresh baseline.
        same_original = (actual_identity[:5] == self.identity[:5] if self in _STANDARD_LOADED else actual_identity == self.identity)
        if ((directory.st_dev, directory.st_ino, directory.st_mode) != expected
                or (named_directory.st_dev, named_directory.st_ino, named_directory.st_mode) != expected
                or not same_original
                or self not in _STANDARD_LOADED and self._identity(os.stat("brain.json", dir_fd=self.directory, follow_symlinks=False)) != self.identity
                or self._file_sha() != self.raw_sha
                or (self._identity(os.fstat(self.descriptor))[:5] != self.identity[:5]
                    if self in _STANDARD_LOADED else self._identity(os.fstat(self.descriptor)) != self.identity)):
            raise ValueError("Standard loaded metadata FD/named file changed during original-evidence reconstruction")
        if self.index_descriptor is not None and (self._identity(os.fstat(self.index_descriptor)) != self.index_identity
                or self._identity(os.stat("connected-runtime.sqlite3", dir_fd=self.directory, follow_symlinks=False)) != self.index_identity):
            raise ValueError("Standard selected original provenance-index generation changed")

    def _index_sha(self):
        digest = hashlib.sha256()
        os.lseek(self.index_descriptor, 0, os.SEEK_SET)
        while True:
            block = os.read(self.index_descriptor, 65536)
            if not block: break
            digest.update(block)
        os.lseek(self.index_descriptor, 0, os.SEEK_SET)
        return digest.hexdigest()

    def complete(self):
        self.require(); self.validate_files()
        if self in _STANDARD_LOADED or self.reads:
            raise RuntimeError("Standard successful load cannot replace an existing or unfinished provenance-index acknowledgement")
        self._bound_record = (self.root, self.connected, self.decoder, self.policy, self.backend,
            self.modules, self.metadata_sha, self.identity, self.raw_sha, self.index_identity, self.index_sha, _source_sha(self.head))
        _STANDARD_LOADED.add(self)  # actual successful loader membership point; NEVER a serialized flag
        self.active, self.original_metadata = False, None

    @contextmanager
    def requested_feedback(self, trace_id, message_id):
        from .standard_regional_feedback import apply_delayed_feedback
        caller = sys._getframe(2)
        while caller is not None and caller.f_code is not apply_delayed_feedback.__code__: caller = caller.f_back
        if (self not in _STANDARD_LOADED or caller is None or caller.f_locals.get("brain") is not self.root
                or caller.f_locals.get("trace_id") != trace_id or caller.f_locals.get("message_id") != message_id):
            raise ValueError("Standard lazy original provenance belongs only to the actual requested Root feedback operation")
        with self.lock:
            if self.query_thread is not None: raise RuntimeError("Standard original feedback index cannot recursively reenter")
            self.query_thread = threading.get_ident()
            try:
                self.validate_files()
                if self.index_descriptor is not None and self._index_sha() != self.index_sha:
                    raise ValueError("Standard selected immutable adoption-index bytes changed after genuine load")
                yield
                self.validate_files()
                if self.index_descriptor is not None and self._index_sha() != self.index_sha:
                    raise ValueError("Standard selected immutable adoption-index bytes changed during requested feedback")
            finally: self.query_thread = None

    @contextmanager
    def original_file(self, path, *, metadata=False, raw_sha=None, canonical_sha=None):
        """Bounded immutable FILE DATA read, never a Source/compute wrapper."""
        import stat
        self.require(); self.validate_files()
        path = Path(path).absolute()
        for parent in (*reversed(path.parent.parents), path.parent):
            info = parent.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise ValueError("Standard original provenance cannot follow a source directory link")
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode): raise ValueError("Standard original provenance requires an exact regular named file")
        read = {"path": path, "identity": self._identity(before), "descriptor": None, "lease": None,
            "pending": True, "error": None, "sha256": None, "value": None, "canonical": None}
        self.reads.append(read)  # Actual cleanup custody BEFORE admission/FD callbacks.
        try:
            read["lease"] = self.policy.reserve_ram(262144 + (32 * before.st_size if metadata else 0),
                "Standard authenticated original metadata/ledger FILE data")
            read["pending"] = False
        except BaseException as error:
            read["error"] = error
            if _known_standard_ram_refusal(self.policy, error):
                read["pending"] = False
                self._close_read(read)
            raise
        try:
            self.validate_files()
            read["descriptor"] = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            self.validate_original_file(read, establish=True)
            if raw_sha is not None and read["sha256"] != raw_sha:
                raise ValueError("Standard original file changed its declared immutable raw digest")
            if metadata:
                with os.fdopen(os.dup(read["descriptor"]), "r", encoding="utf-8") as incoming: value = json.load(incoming)
                if canonical_sha is not None and _source_sha(value) != canonical_sha:
                    raise ValueError("Standard original metadata changed its original canonical body")
                read["value"], read["canonical"] = value, _source_sha(value)
                self.validate_original_file(read)
                read["lease"].mark_allocated()  # actual decoded containers; sample reconciliation, never an RSS-zero claim
                yield value
            else:
                from .connected_runtime import _readonly
                with _readonly(path) as connection: yield connection
            self.validate_original_file(read)
            self.validate_files()
        finally:
            self._close_read(read)

    def validate_original_file(self, read, *, establish=False):
        self.require()
        if not any(value is read for value in self.reads) or read["descriptor"] is None:
            raise ValueError("Standard original file has no actual admitted descriptor custody")
        if self._identity(os.fstat(read["descriptor"])) != read["identity"] or self._identity(read["path"].lstat()) != read["identity"]:
            raise ValueError("Standard original named file was replaced during provenance reading")
        digest = hashlib.sha256()
        os.lseek(read["descriptor"], 0, os.SEEK_SET)
        while True:
            block = os.read(read["descriptor"], 65536)
            if not block: break
            digest.update(block)
        os.lseek(read["descriptor"], 0, os.SEEK_SET)
        if establish: read["sha256"] = digest.hexdigest()
        elif digest.hexdigest() != read["sha256"]: raise ValueError("Standard original immutable file bytes changed")
        if self._identity(os.fstat(read["descriptor"])) != read["identity"] or self._identity(read["path"].lstat()) != read["identity"]:
            raise ValueError("Standard original file changed during bounded hashing")
        if read["value"] is not None and _source_sha(read["value"]) != read["canonical"]:
            raise ValueError("Standard original parsed metadata changed across its admitted FILE read")

    @contextmanager
    def metadata_admission(self, size, purpose):
        self.require(); self.validate_files()
        read = {"descriptor": None, "lease": None, "pending": True, "error": None}
        self.reads.append(read)
        try:
            try:
                read["lease"] = self.policy.reserve_ram(size, purpose)
                read["pending"] = False
            except BaseException as error:
                read["error"] = error
                if _known_standard_ram_refusal(self.policy, error): read["pending"] = False
                raise
            self.validate_files()
            for original in self.reads:
                if original.get("path") is not None: self.validate_original_file(original)
            yield
            read["lease"].mark_allocated()  # actual parsed metadata may escape to its real membership owner
            self.validate_files()
            for original in self.reads:
                if original.get("path") is not None: self.validate_original_file(original)
        finally: self._close_read(read)

    def _close_read(self, read):
        if read["descriptor"] is not None: os.close(read["descriptor"]); read["descriptor"] = None
        if read["lease"] is not None: read["lease"].release(); read["lease"] = None
        if read["pending"]:
            error = RuntimeError("Standard original-file metadata allocation has unresolved pre-return custody")
            error.retirement_owner, error.operation_error = self, read["error"]
            raise error
        for index, value in enumerate(self.reads):
            if value is read:
                del self.reads[index]
                break

    def close(self):
        if self.closed: return
        self.active = False  # revoke issuance BEFORE fallible cleanup, not cleanup permission
        _STANDARD_LOADED.discard(self)
        self._record = self._bound_record = None
        try:
            while self.reads: self._close_read(self.reads[0])
            if self.index_descriptor is not None: os.close(self.index_descriptor); self.index_descriptor = None
            if self.descriptor is not None: os.close(self.descriptor); self.descriptor = None
            if self.directory is not None: os.close(self.directory); self.directory = None
            if self.lease is not None: self.lease.release(); self.lease = None
            if self.reservation_pending:
                error = RuntimeError("Standard loaded provenance retains an unresolved pre-return metadata allocation")
                error.retirement_owner, error.operation_error = self, self.reservation_error
                raise error
        except BaseException as error:
            error.retirement_owner = self
            raise
        self.closed = True
        self.metadata = self.original_metadata = self.modules = self.head = None
        self.warm_publication = None  # only AFTER actual FD/RAM cleanup ACK


def acknowledge_standard_participant_load(root, metadata):
    from .brain import AdaptiveBrain
    from .standard_connected_runtime import connected_standard_routes
    caller = sys._getframe(1)
    if (type(root) is not AdaptiveBrain or caller.f_code is not AdaptiveBrain._load_impl.__func__.__code__
            or caller.f_locals.get("cls") is not AdaptiveBrain
            or caller.f_locals.get("brain") is not root or caller.f_locals.get("metadata") is not metadata):
        raise ValueError("Standard original membership acknowledgement requires the actual successful loader return")
    if root._connected_regions is None or not connected_standard_routes(root.decoder): return
    if root.__dict__.get("_standard_participant_load_acknowledgement") is not None:
        raise RuntimeError("Standard original load acknowledgement still owns unfinished provenance cleanup")
    value = StandardLoadedParticipantAcknowledgement(_STANDARD_KEY, root, metadata)
    root.__dict__["_standard_participant_load_acknowledgement"] = value  # BEFORE first admission
    try:
        value.prepare()
        value.complete()
    except BaseException:
        value.close()
        if root.__dict__.get("_standard_participant_load_acknowledgement") is value:
            root.__dict__.pop("_standard_participant_load_acknowledgement")
        raise


class StandardWarmAdoptionPublication:
    """Actual assembler -> selected FILE -> lazy membership-index lifetime.

    Only DATA/membership is acknowledged. The real constructor/collector owns
    neural creation and persistence; this is not a loader, Source or model.
    """
    def __init__(self, key, root):
        from .brain import AdaptiveBrain
        from .full_merge import LoadedConnectedRegions
        if key is not _STANDARD_KEY or type(root) is not AdaptiveBrain or type(root._connected_regions) is not LoadedConnectedRegions:
            raise TypeError("warm Standard provenance requires the actual completed native assembler")
        self.root, self.connected, self.decoder, self.policy = root, root._connected_regions, root.decoder, root.resource_policy
        self.modules = tuple(getattr(root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))
        self.descriptor_sha, self.adoption_sha = _source_sha(self.connected.descriptor), _source_sha(root.connected_runtime_adoption)
        self.thread, self.phase = threading.get_ident(), "prepared"
        self._observing, self._settling = False, False
        self.observation = self.proof = self.index = None
        self.metadata_sha = None
        _STANDARD_WARMS.add(self)
        self._record = (root, self.connected, self.decoder, self.policy, self.modules,
            self.descriptor_sha, self.adoption_sha, self.thread)

    def require(self):
        if (type(self) is not StandardWarmAdoptionPublication or self not in _STANDARD_WARMS
                or self.thread != threading.get_ident() or self.root.__dict__.get("_standard_warm_adoption_publication") is not self
                or self.root._connected_regions is not self.connected or self.root.decoder is not self.decoder
                or self.root.resource_policy is not self.policy
                or self.modules != tuple(getattr(self.root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))
                or self._record != (self.root, self.connected, self.decoder, self.policy, self.modules,
                    self.descriptor_sha, self.adoption_sha, self.thread)
                or _source_sha(self.connected.descriptor) != self.descriptor_sha
                or _source_sha(self.root.connected_runtime_adoption) != self.adoption_sha):
            raise ValueError("warm Standard provenance lost its actual assembler/registered original roles")

    def require_index_issuer(self, index):
        from .root_metadata_publication import RootMetadataPublication
        self.require()
        if (self.index is not index or index.root is not self.root or self.observation is None
                or type(self.proof) is not RootMetadataPublication or self.observation.proof() is not self.proof
                or index.original_metadata is not self.proof.metadata):
            raise ValueError("warm Standard index has no actual selected assembler-publication issuer")
        self.proof.require(self.root.engine_path)

    def commit(self, proof):
        from .root_metadata_publication import RootMetadataPublication
        self.require()
        if type(proof) is not RootMetadataPublication or self.observation is None or self.observation.proof() is not proof:
            raise TypeError("warm Standard index cannot use a save return/JSON/File-only substitute")
        proof.require(self.root.engine_path)
        metadata = proof.metadata
        if (metadata.get("brain_id") != self.root.brain_id or _source_sha(metadata.get("connected_regions")) != self.descriptor_sha
                or _source_sha(metadata.get("connected_runtime_adoption")) != self.adoption_sha
                or metadata.get("conversation") != self.root.conversation.summary()):
            raise ValueError("warm Standard index is not the actual selected original adoption/ledger")
        if self.phase == "committed":
            if proof.canonical_sha256 != self.metadata_sha: raise ValueError("warm membership ACK retry changed its original publication")
            return self.index.require()
        self.proof = proof
        if self.index is not None and self.index in _STANDARD_LOADED:
            # Actual index bind completed but its callback RETURN was lost.
            # Reconcile the SAME privately issued lifetime; never rebuild it.
            self.metadata_sha, self.phase = proof.canonical_sha256, "committed"
            return self.index.require()
        if self.index is not None:
            # A known pre-admission refusal may retire cleanly. Unknown
            # pre-return allocation/close failures retain this exact shell.
            self.index.close()
            if self.root.__dict__.get("_standard_participant_load_acknowledgement") is self.index:
                self.root.__dict__.pop("_standard_participant_load_acknowledgement")
            self.index = None
        if self.index is None:
            value = object.__new__(StandardLoadedParticipantAcknowledgement)
            # This shell owns NO model; retain it before its first metadata
            # admission/open/RETURN failure. Constructor fields are prepared
            # without a quota call; the actual FILE witness then issues it.
            self.index = value
            value.__init__(_STANDARD_KEY, self.root, metadata, _warm_publication=self)
            self.root.__dict__["_standard_participant_load_acknowledgement"] = value
        self.index.prepare()
        self.index.complete()
        self.metadata_sha, self.phase = proof.canonical_sha256, "committed"
        return self.index.require()

    def require_retirement(self):
        self.require()
        if self.observation is None: return
        fate = self.observation.resolve_fate()
        if fate == "unknown" or fate == "selected" and not self.observation.acknowledged:
            from .offload import NeuralStateResourcePause
            error = NeuralStateResourcePause("warm Standard assembly retains its actual selected-vs-old publication and index custody",
                {"paused": True, "recoverable": True, "standardAdoptionPublicationPending": True, "publicationFate": fate})
            error.retirement_owner = self
            raise error

    def resume_settlement(self):
        self.require()
        if self._observing or self._settling:
            raise RuntimeError("Standard adoption settlement cannot reenter its original Save/observer")
        self._settling = True
        try:
            if self.observation is None: return
            fate = self.observation.resolve_fate()
            if fate == "unknown":
                from .offload import NeuralStateResourcePause
                error = NeuralStateResourcePause("warm Standard assembly retains its original unknown publication/source",
                    {"paused": True, "recoverable": True, "standardAdoptionPublicationPending": True, "publicationFate": fate})
                error.retirement_owner = self
                raise error
            if fate == "selected": self.observation.retry_notification()
            elif fate == "old": self.observation.retire_old()
            # UNKNOWN still refuses here and retains the same Root/source.
            # Neither path invokes Save, a learner or a replacement observer.
            self.require_retirement()
            if self.root.__dict__.get("_standard_warm_adoption_publication") is self:
                self.root.__dict__.pop("_standard_warm_adoption_publication")
        finally:
            self._settling = False


def retry_standard_adoption_settlement(root):
    """Actual close hook: settle only its SAME original warm FILE observer."""
    value = root.__dict__.get("_standard_warm_adoption_publication")
    if value is None: return
    if type(value) is not StandardWarmAdoptionPublication or value not in _STANDARD_WARMS or value.root is not root:
        raise TypeError("Standard warm settlement has another actual Root/source owner")
    StandardWarmAdoptionPublication.resume_settlement(value)


def require_standard_adoption_settled(root):
    value = root.__dict__.get("_standard_warm_adoption_publication")
    if value is None: return
    if type(value) is not StandardWarmAdoptionPublication or value not in _STANDARD_WARMS or value.root is not root:
        raise TypeError("Standard warm adoption publication has another actual metadata/index owner")
    value.require_retirement()


@contextmanager
def observe_standard_adoption_index(root):
    """Only the REAL assembler's existing Root save receives this observer."""
    from .full_merge import assemble_full_merge
    caller = sys._getframe(2)
    while caller is not None and caller.f_code is not assemble_full_merge.__code__: caller = caller.f_back
    if caller is None or caller.f_locals.get("brain") is not root:
        raise ValueError("Standard warm membership requires its actual native assembly publication")
    from .standard_connected_runtime import connected_standard_routes
    if not connected_standard_routes(root.decoder):
        yield None
        return
    if root.__dict__.get("_standard_participant_load_acknowledgement") is not None:
        # An already genuinely loaded assembly owns its original immutable
        # index lifetime. A later Save is not a fresh membership issuer.
        root.__dict__["_standard_participant_load_acknowledgement"].require()
        yield None
        return
    if root.__dict__.get("_standard_warm_adoption_publication") is not None:
        raise RuntimeError("the original warm Standard adoption publication must settle first")
    value = StandardWarmAdoptionPublication(_STANDARD_KEY, root)
    root.__dict__["_standard_warm_adoption_publication"] = value
    from .root_metadata_publication import observe_root_metadata_publication
    value._observing = True
    try:
        with observe_root_metadata_publication(root, value.commit) as observed:
            value.observation = observed
            yield value
    finally:
        value._observing = False
    if observed.acknowledged:
        root.__dict__.pop("_standard_warm_adoption_publication")


class StagedEvents:
    def __init__(self):
        self.rows = []

    def append(self, kind, payload, job_id=None):
        self.rows.append((kind, copy.deepcopy(payload), job_id))


def registered_owner(root, path):
    connected = root._connected_regions
    for position, identifier in enumerate(path):
        matches = [region for region in connected.decoder.regions if region.identity.region_id == identifier]
        if len(matches) != 1:
            raise ValueError("inherited execution lost its exact registered native owner")
        region = matches[0]
        if position == len(path) - 1:
            return region, connected.memories[identifier], (connected.nested or {}).get(identifier)
        connected = (connected.nested or {}).get(identifier)
        if connected is None:
            raise ValueError("inherited execution addresses a missing nested native owner")
    raise ValueError("inherited execution has no native owner")


def private_runtime_engine(source, destination, policy):
    """Private writable pointers/databases; immutable tensors may share inodes."""
    destination = Path(destination)
    if destination.exists():
        if destination.is_symlink() or not destination.is_dir():
            raise ValueError("inherited runtime engine is not an owned directory")
        return destination
    destination.mkdir(parents=True, mode=0o700)
    try:
        for name in ("core.safetensors", "plasticity.safetensors"):
            origin = source / name
            if origin.is_symlink() or not origin.is_file():
                raise ValueError("inherited runtime is missing its exact native tensor seal")
            target = destination / name
            try:
                os.link(origin, target)
            except OSError:
                policy.require_disk(origin.stat().st_size, "inherited immutable native tensor closure")
                shutil.copyfile(origin, target)
                with target.open('rb') as synced:
                    os.fsync(synced.fileno())
        atomic_write_json(destination / "brain.json", read_json(source / "brain.json"))
        from .concept_id_views import IdView
        import json
        views = source / "state/concept-id-views"
        if views.exists():
            if views.is_symlink() or not views.is_dir():
                raise ValueError("inherited structural arguments have an unsafe view directory")
            for path in views.iterdir():
                if path.name.startswith('.'):
                    continue
                if path.is_symlink() or not path.is_file():
                    raise ValueError("inherited structural argument view is not a regular file")
                with path.open('rb') as incoming:
                    header = json.loads(incoming.readline(4096))
                descriptor = {**header, 'path': 'state/concept-id-views/' + path.name,
                    'sha256': path.stem, 'bytes': path.stat().st_size}
                IdView(source, descriptor, brain_id=header['brainId'], turn_id=header['turnId'])
                policy.require_disk(path.stat().st_size + 65536, "inherited exact structural arguments")
                target = destination / descriptor['path']; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                with target.open('rb') as synced:
                    os.fsync(synced.fileno())
        for name in ("conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3"):
            origin, target = source / name, destination / name
            if origin.is_symlink() or not origin.is_file():
                raise ValueError("inherited runtime activity database is missing")
            policy.require_disk(origin.stat().st_size * 2 + 65536, "inherited private runtime activity")
            for suffix in ('-wal', '-journal'):
                sidecar = Path(str(origin) + suffix)
                if sidecar.exists() and sidecar.stat().st_size:
                    raise ValueError("freeze/checkpoint inherited runtime SQLite before borrowing its immutable state")
            target.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(origin.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as incoming, closing(sqlite3.connect(target)) as outgoing:
                incoming.backup(outgoing, pages=256)
                if outgoing.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("inherited private activity failed integrity verification")
                outgoing.execute("PRAGMA journal_mode=DELETE")
        return destination
    except BaseException:
        # This exact destination was created by this call and is not a parent
        # snapshot. Removing an incomplete private activity copy is recoverable.
        shutil.rmtree(destination)
        raise


def discard_new_private_runtime(root, entry_id, runtime):
    """Only a generated, unreferenced failed-prepare UUID, never a source."""
    runtime = Path(runtime).resolve()
    expected = (root.engine_path / 'connected-executions' / entry_id / 'runtime').resolve()
    import re
    if (runtime.name != 'engine' or runtime.parent.parent != expected
            or not re.fullmatch('[a-f0-9]{32}', runtime.parent.name)):
        raise ValueError('failed native runtime cleanup target is not its generated UUID')
    if runtime.parent.is_symlink():
        raise ValueError('failed native runtime cleanup cannot follow links')
    if runtime.parent.is_dir():
        shutil.rmtree(runtime.parent)


class BorrowedRegionalOwner:
    def __init__(self, root, entry, source_engine, runtime_engine):
        self.root, self.leases, self.configs, self.flags, self.closed = root, [], [], [], False
        self.standard_source = None
        try:
            self._initialize(root, entry, source_engine, runtime_engine)
            _BORROWED.add(self)
        except BaseException:
            self.close()
            raise

    def _initialize(self, root, entry, source_engine, runtime_engine):
        from .brain import AdaptiveBrain
        self.root, self.entry = root, entry
        self.region, self.memory, self.nested = registered_owner(root, entry["regionPath"])
        self.source = Path(source_engine)
        self.runtime = Path(runtime_engine)
        self.saved = read_json(self.source / "brain.json")
        if self.saved.get("brain_id") != entry["parentId"]:
            raise ValueError("inherited native owner metadata changed identity")
        # A Python owner view is not a second model: no constructor, random
        # initialization, module duplication, dtype conversion or optimizer.
        view = object.__new__(AdaptiveBrain)
        view.__dict__.update(root.__dict__)
        self.brain = view
        view.brain_id = entry["parentId"]
        view.storage_path, view.engine_path = self.runtime.parent, self.runtime
        view.config = OmniConfig.from_dict(copy.deepcopy(self.saved["config"]))
        if str(root.device) != entry["backend"]:
            raise ValueError("exact inherited continuation requires its recorded compute backend")
        view._connected_regions = self.nested
        view._connected_graph_states = copy.deepcopy(self.saved.get("connected_graph_states"))
        view.connected_executions = None
        # Host/root app observations have a different FIFO/evidence owner.
        # A shallow root head must never masquerade as a parent receipt chain.
        view.app_observation_frontier = copy.deepcopy(self.saved.get('app_observation_frontier'))
        view.connected_pending_ingestions = copy.deepcopy(self.saved.get("connected_pending_ingestions", []))
        view.connected_runtime_adoption = copy.deepcopy(self.saved.get("connected_runtime_adoption"))
        for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
            setattr(view, name, getattr(self.region, name))
        view.memory, view.liquid_state = self.memory, self.region.liquid_state
        view.mutable_state_manifest = copy.deepcopy(self.saved["mutable_state"])
        from .activity_clock import ActivityClock
        if 'activity_clock' not in self.saved:
            raise ValueError("unsupported inherited snapshot: no persisted source activity clock")
        view.activity_clock = ActivityClock.from_state(self.saved['activity_clock'],
            legacy_markers=tuple(self.saved.get(name, 0.) for name in
                ('last_activity_decay', 'last_idle_cycle_at', 'last_idle_visible_action_at')))
        for name in ("counters", "training_sources", "completed_ingestions", "completed_chat_turns", "accepted_chat_inputs",
                     "pending_chat_slow_learning", "completed_chat_slow_learning", "ingestion_checkpoints", "ingestion_joint_generation",
                     "workspace_items", "current_context", "fresh_attention_boundary", "modality_training", "installed_modality_packs",
                     "supplementary_capability_receipts", "ground_up_training_manifest", "geometry_holdout_registration", "packed_ternary_manifest",
                     "created_at", "updated_at", "novelty_streak", "growth_pause", "resource_pause", "last_activity_decay", "last_idle_cycle_at", "last_idle_visible_action_at"):
            setattr(view, name, copy.deepcopy(self.saved.get(name, getattr(root, name, None))))
        view.recent_token_context = list(self.saved.get("recent_token_context", []))
        view.recent_token_activity = RecentTokenActivity.from_state(self.saved.get("recent_token_activity"),
            view.recent_token_context, human_id=view.tokenizer.human_id)
        view._fresh_attention_paged_clear_pending = False
        view._connected_recovery_required = False
        view._live_paging_cache_directory = root._live_paging_cache_directory / "ancestral" / entry["id"]
        view._live_paging_cache_directory.mkdir(parents=True, exist_ok=True)
        plastic = BoundedTensorFile(self.source / "plasticity.safetensors")

        def tensor(name):
            if name not in plastic.specs:
                return None
            size = plastic.specs[name].byte_count
            self.leases.append(root.resource_policy.reserve_ram(size + 4096, "inherited temporary native activity"))
            return plastic.tensor(name)

        working = tensor("state.working_memory")
        view.working_memory = [] if working is None else [row for row in working]
        if len(view.workspace_items) != len(view.working_memory):
            raise ValueError("inherited working activity differs from its source owner")
        afterimages = tensor("memory_lifecycle.afterimage_vectors")
        if afterimages is None:
            afterimages = tensor("memory_lifecycle.scratch_vectors")
        view.memory_lifecycle = OrganicMemoryLifecycle.from_state(self.saved.get("memory_lifecycle"),
            {} if afterimages is None else {"memory_lifecycle.afterimage_vectors": afterimages})
        for field, name in (("language", "state.starter_action_language_features"),
                            ("internal", "state.starter_action_internal_features"), ("target", "state.starter_action_targets")):
            setattr(view, "_starter_action_" + field + "_cache", tensor(name))
        view.slow_anchors, view.slow_importance = {}, {}
        view.replay = DurableReplayBuffer(self.runtime / "state/replay.sqlite3", root.resource_policy)
        view.paged_working_memory = PagedWorkingMemory(self.runtime / "state/working-memory.sqlite3", root.resource_policy)
        from .working_activity import checkpoint_wall_time
        view.paged_working_memory.bind_activity_clock(lambda: view._owned_activity_clock().now(),
            checkpoint_wall_at=checkpoint_wall_time(self.saved.get("updated_at")))
        view.conversation = NeuralConversationLedger(self.runtime / "conversation.sqlite3", view.brain_id)
        view.messages, view.traces = [], []
        view.events = StagedEvents()
        self.before_counters = copy.deepcopy(view.counters)
        self.before_lifecycle = view.memory_lifecycle.metadata()
        self.before_pending = {row["jobId"] for row in view.pending_chat_slow_learning}
        with view.replay._connect() as database:
            self.before_replay_sequence = database.execute("SELECT COALESCE(MAX(sequence),0) FROM replay").fetchone()[0]
        # Resources remain one root lease. A regional fast observation cannot
        # reconfigure the shared KV pager or serialize the root optimizer.
        view._configure_working_attention_resources = lambda: None
        view._maintain_neural_state_resources = lambda: view._state_offload_status(root.resource_policy.status())
        view.runtime_card = lambda: {"inheritedNativeOwner": entry["parentId"], "hiddenBehavioralPromptTokens": 0}
        view.metrics = lambda: {"inheritedNativeOwner": entry["parentId"]}
        # The enclosing root first-write transaction already journals these
        # identical modules/stores. Do not open a second nested transaction.
        def learn(self, text, kind="knowledge", source="conversation", source_label="", steps=None,
                  importance=.5, structural_detail=True):
            if steps not in (None, 0) or steps is None and self.config.online_steps:
                raise ValueError("inherited completion queues slow learning rather than running another training job")
            return self._learn_experience_impl(text, kind=kind, source=source, source_label=source_label,
                steps=0, importance=importance, structural_detail=structural_detail)
        view.learn_experience = MethodType(learn, view)

    def enter(self):
        from .execution_rng import capture_execution_rng
        from .basic_learning import basic_domain_for_brain
        self.rng = None if basic_domain_for_brain(self.root) is not None else capture_execution_rng(self.root.device)
        seen = set()
        for owner in self.brain._trainable_modules():
            for module in owner.modules():
                if id(module) in seen:
                    continue
                seen.add(id(module)); self.flags.append((module, module.training))
                config = getattr(module, "config", None)
                if config is not None and hasattr(config, "max_seq_len"):
                    self.configs.append((config, config.max_seq_len))
                    config.max_seq_len = self.brain.config.max_seq_len
        return self

    def stage_standard_source(self, session, store, manifest):
        from .standard_regional import standard_regional_for
        if not any(standard_regional_for(node) is not None for node in self.brain.decoder.modules()
                if hasattr(node, "config") and hasattr(node.config, "d_model")):
            return None
        if self.standard_source is not None: raise RuntimeError("borrowed Standard source already has an exact binding")
        self.brain.__dict__["_standard_inherited_borrowed_owner"] = self
        value = object.__new__(StandardInheritedSourceBinding)
        value.closed, value.token = False, None
        self.standard_source = value  # retain proof/context before any callback/exception
        value.__init__(_STANDARD_KEY, self, session, store, manifest)
        value.activate()
        return value

    def close(self):
        if self.closed:
            return
        if self.standard_source is not None: self.standard_source.close()
        # Standard source revocation above precedes any fallible retirement.
        # Keep the actual borrowed owner retryable if reader/lease ACK fails;
        # old tiers retain their existing close behavior.
        if self.standard_source is None: self.closed = True
        for config, value in reversed(self.configs):
            config.max_seq_len = value
        # Assign individual flags: .train() recursively would overwrite a
        # deliberately mixed child mode belonging to the connected owner.
        for module, value in self.flags:
            module.training = value
        if getattr(self, "rng", None) is not None:
            from .execution_rng import restore_execution_rng
            restore_execution_rng(self.rng, self.root.device)
        if hasattr(self, "brain") and hasattr(self.brain, "conversation") and self.brain.conversation is not self.root.conversation:
            self.brain.conversation.close()
        if self.standard_source is None:
            for lease in self.leases: lease.release()
            self.leases.clear()
        else:
            while self.leases:
                self.leases[0].release(); self.leases.pop(0)
            self.closed = True
        # Deliberately never call AdaptiveBrain.close: modules, pagers and
        # graph indices are registered root owners, not borrowed-view owners.
