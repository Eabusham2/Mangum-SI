"""Actual saved-root evidence for a Basic batch, not a caller commit flag.

The complete factory gate is mandatory. Component tests cannot construct this
owner. Settlement reads the actual brain metadata and its selected existing
MSS generation, including every Basic stream and the private CPU RNG. A local
learning head, RPC acknowledgement or returned dictionary is never a root fate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import weakref

import torch

from .basic_native_factory import require_basic_domain
from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError
from .bounded_tensor_io import BoundedTensorFile
from .offload import MutableStateStore
from .persistence import read_json


_KEY = object()
_OWNERS, _FATES = weakref.WeakSet(), weakref.WeakSet()
_BY_BRAIN, _BY_DOMAIN = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_RETIREMENTS = weakref.WeakKeyDictionary()
_CUSTODY = set()
_SCRATCH = weakref.WeakKeyDictionary()
RNG_KEY = "state.basic_private_rng"


def _data_sha(value):
    """Canonical closed DATA comparison preserves int/bool/float distinctions."""
    digest=hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).iterencode(value):
        digest.update(part.encode("utf-8"))
    return digest.digest()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""): digest.update(block)
    return digest.hexdigest()


def _tensor_sha(path, spec, scratch):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb", buffering=0) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode): raise BasicSourceIntegrityError("Basic committed role is not a regular file")
        handle.seek(spec.offset); remaining, digest = spec.byte_count, hashlib.sha256()
        while remaining:
            count = min(remaining, len(scratch))
            if handle.readinto(memoryview(scratch)[:count]) != count:
                raise BasicSourceIntegrityError("Basic committed role was truncated")
            digest.update(memoryview(scratch)[:count]); remaining -= count
        after = os.fstat(handle.fileno()); named = path.stat(follow_symlinks=False)
        identity = lambda item: (item.st_dev, item.st_ino, item.st_mode, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
        if identity(before) != identity(after) or identity(before) != identity(named):
            raise BasicSourceIntegrityError("Basic committed role changed during exact byte verification")
    return digest.digest()


def basic_outer_owner_for_brain(brain):
    owner = _BY_BRAIN.get(brain)
    if owner is not None: require_basic_outer_owner(owner, owner.domain)
    return owner


def basic_outer_owner_for_domain(domain):
    owner = _BY_DOMAIN.get(domain)
    if owner is not None: require_basic_outer_owner(owner, domain)
    return owner


def require_basic_outer_owner(value, domain):
    if type(value) is not BasicOuterOwner or value not in _OWNERS or value.domain is not domain:
        raise TypeError("Basic root publication has no actual privately issued parent")
    value.require()
    if value._busy: raise RuntimeError("Basic outer owner cannot reenter admission/settlement/cleanup")
    return value


def require_basic_outer_fate(value, snapshot):
    if (type(value) is not BasicOuterFate or value not in _FATES or value.snapshot is not snapshot
            or value.owner is not snapshot.outer_owner or value.owner._fate is not value):
        raise TypeError("Basic root fate is not this actual snapshot's verified saved-root receipt")
    value.owner.require()
    return value


def require_basic_outer_retired(value, brain, domain):
    """Cleanup-only ACK for this issued parent; never a source/commit grant."""
    receipt = _RETIREMENTS.get(value)
    if (type(value) is not BasicOuterOwner or value not in _OWNERS or receipt is None
            or receipt[0]() is not brain or receipt[1]() is not domain
            or receipt[2] != threading.get_ident() or value.brain is not brain or value.domain is not domain
            or value.thread != receipt[2] or value.snapshot is not (None if receipt[3] is None else receipt[3]())
            or not value._closed or value._busy or value._pending_reserve or value._unknown
            or value._lease is not None or value._scratch is not None
            or _BY_BRAIN.get(brain) is value or _BY_DOMAIN.get(domain) is value
            or brain.__dict__.get("_basic_outer_fate_owner") is value or domain._outer_owner is value):
        raise RuntimeError("Basic parent has no exact actual completed retirement receipt")
    return value


class BasicOuterFate:
    def __init__(self, key, owner, snapshot, metadata_sha, pointer):
        if key is not _KEY: raise TypeError("Basic root receipts have no public or serialized issuer")
        self.owner, self.snapshot, self.metadata_sha = owner, snapshot, metadata_sha
        self.pointer = copy.deepcopy(pointer)
        _FATES.add(self)


class BasicOuterOwner:
    def __init__(self, key, brain, domain):
        if key is not _KEY: raise TypeError("Basic outer owners have no public or saved constructor")
        from .brain import AdaptiveBrain
        from .basic_learning import basic_domain_for_roots
        if type(brain) is not AdaptiveBrain: raise TypeError("Basic parent must be the actual application brain")
        require_basic_domain(domain).require_brain_coverage()
        roots = tuple(brain._slow_transaction_modules().items())
        if (basic_domain_for_roots(tuple(value for _name, value in roots)) is not domain
                or brain.resource_policy is not domain.policy or brain.core_pager is not domain.pager
                or type(brain.state_store) is not MutableStateStore or brain.state_store.policy is not domain.policy
                or brain.state_store.brain_id != brain.brain_id):
            raise BasicSourceIntegrityError("Basic parent does not own the actual complete brain/pager/MSS source")
        if _BY_BRAIN.get(brain) is not None or _BY_DOMAIN.get(domain) is not None:
            raise RuntimeError("Basic source already has a real enclosing root owner")
        self.brain, self.domain, self.roots = brain, domain, roots
        self.policy, self.pager, self.store = domain.policy, domain.pager, brain.state_store
        self.brain_id, self.engine_path, self.store_path = brain.brain_id, Path(brain.engine_path).resolve(), Path(brain.state_store.path).resolve()
        self.thread, self.snapshot, self._fate, self._lease = threading.get_ident(), None, None, None
        self._closed, self._busy, self._unknown, self._scratch = False, False, False, None
        self._host=None
        self._pending_reserve = False
        self._before_pointer = copy.deepcopy(brain.mutable_state_manifest)
        path = self.engine_path / "brain.json"
        self._before_sha = _sha(path) if path.is_file() else None
        _OWNERS.add(self); _CUSTODY.add(self)
        _BY_BRAIN[brain], _BY_DOMAIN[domain] = self, self
        # Strong custody precedes the first fallible admission. The weak maps,
        # not these inspectable fields, supply the actual issuer membership.
        brain.__dict__["_basic_outer_fate_owner"] = self
        domain._outer_owner = self
        self._busy = True
        try:
            from .basic_host_phase import prepare_basic_host_parent
            self._host=prepare_basic_host_parent(self)
            self._pending_reserve=True # ONLY the actual parent's following reserve.
            with self._host.callback():
                self._lease = self.policy.reserve_ram(1048576 + len(domain._owners) * 16384,
                    "Basic exact saved-root fate verification")
            from .offload import _PolicyResourceLease
            if (type(self._lease) is not _PolicyResourceLease or self._lease._lease.ledger is not self.policy.shared_ledger
                    or self._lease._lease.kind != "ram"):
                raise BasicSourceIntegrityError("Basic parent did not receive its actual policy lease")
            self._pending_reserve = False
            self._scratch = bytearray(65536)
            _SCRATCH[self] = self._scratch
            self.require()
            if (_sha(path) if path.is_file() else None) != self._before_sha:
                raise BasicSourceIntegrityError("Basic original root metadata changed during parent admission")
        except BaseException as error:
            from .basic_batch_snapshot import _known_ram_refusal
            if _known_ram_refusal(error, self.policy): self._pending_reserve = False
            error.retirement_owner = self
            raise
        finally: self._busy = False

    def require(self):
        brain, domain = self.brain, self.domain
        if (self not in _OWNERS or self._closed or threading.get_ident() != self.thread
                or _BY_BRAIN.get(brain) is not self or _BY_DOMAIN.get(domain) is not self
                or brain.__dict__.get("_basic_outer_fate_owner") is not self or domain._outer_owner is not self
                or brain.brain_id != self.brain_id or brain.resource_policy is not self.policy or brain.core_pager is not self.pager
                or brain.state_store is not self.store or self.store.policy is not self.policy
                or self.store.brain_id != self.brain_id or Path(brain.engine_path).resolve() != self.engine_path
                or Path(self.store.path).resolve() != self.store_path
                or tuple(brain._slow_transaction_modules().items()) != self.roots):
            raise BasicSourceIntegrityError("Basic root publication lost its original actual application source")
        domain._require_origin()
        if self._host is not None:
            if self._host.closed:self._host.require_cleanup_current(verify_bytes=True)
            else:self._host.require(verify_bytes=True)
        return self

    def bind_snapshot(self, snapshot):
        self.require()
        if self._busy: raise RuntimeError("Basic parent cannot adopt a batch during its own callback")
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(snapshot, self.domain)
        if snapshot.outer_owner is not self or self.snapshot not in (None, snapshot):
            raise RuntimeError("Basic parent cannot adopt a different enclosing byte beforeimage")
        self.snapshot = snapshot

    def reconcile_publication(self):
        """Known real commit -> private receipt; known old root -> None.

        Corrupt/changed/unverifiable metadata is UNKNOWN, not permission to
        restore weights over a possible root commit. Read-only recovery never
        rewrites files or calls MSS.recover/publish.
        """
        self.require()
        if self._busy: raise RuntimeError("Basic root settlement cannot reenter its own verification")
        if self._fate is not None: return self._fate
        path = self.engine_path / "brain.json"
        actual = _sha(path) if path.is_file() else None
        if actual == self._before_sha:
            try:
                if self._before_pointer is not None: self.store._generation(self._before_pointer)
            except BaseException as error:
                self._unknown = True
                raise BasicOwnerCleanupPending(self, error) from error
            self._unknown = False
            return None
        if actual is None or self.snapshot is None or self._scratch is None:
            self._unknown = True
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic root publication is not known old or committed"))
        self._busy = True
        try:
            if self._scratch is not _SCRATCH.get(self) or type(self._scratch) is not bytearray or len(self._scratch) != 65536:
                raise BasicSourceIntegrityError("Basic root verification lost its actual bounded transfer allocation")
            from .basic_batch_snapshot import basic_learning_head_record, _rng_sha
            from .basic_native_state import basic_domain_state_record
            if self.snapshot._publication is not None and self.snapshot._restoration is None:
                if self.snapshot._publication.closed:self.snapshot._require_prefix_frontier()
                else:self.snapshot._publication.reconcile()
            local = self.snapshot._local_head
            router=self.snapshot._router
            participants=self.snapshot._activity_participants()
            if (local is None or self.domain._learning_head is not local
                    or type(local) is not tuple or len(local) != 3
                    or (local[0] != self.snapshot._before_head[0] + 1 if not participants
                        else local[0]<=self.snapshot._before_head[0]or any(not value.verify_outer_head(local)for value in participants))
                    or self.snapshot.phase not in ("local-published", "detached")):
                raise BasicSourceIntegrityError("changed Basic root has no exact this-batch local publication")
            self.snapshot._require_current(verify_bytes=True)
            metadata = read_json(path)
            pointer = metadata.get("mutable_state")
            if (metadata.get("brain_id") != self.brain_id or type(pointer) is not dict
                    or pointer != self.brain.mutable_state_manifest):
                raise BasicSourceIntegrityError("Basic saved root lost its actual selected MSS identity")
            generation = self.store._generation(pointer)
            head = basic_learning_head_record(self.domain)
            domain_record=basic_domain_state_record(self.domain)
            selected_metadata=generation.get("metadata",{})
            if (generation.get("brainId") != self.brain_id or _data_sha(metadata.get("basicLearning")) != _data_sha(head)
                    or _data_sha(selected_metadata.get("basicLearning")) != _data_sha(head)
                    or _data_sha(metadata.get("basicNativeDomain")) != _data_sha(domain_record)
                    or _data_sha(selected_metadata.get("basicNativeDomain")) != _data_sha(domain_record)):
                raise BasicSourceIntegrityError("Basic saved root did not commit its exact local learning head")
            if self.domain._connected_rng_bank is not None:
                from .basic_origin import basic_birth_metadata
                birth=basic_birth_metadata(self.brain)
                if(any(_data_sha(metadata.get(key))!=_data_sha(value)or _data_sha(selected_metadata.get(key))!=_data_sha(value)
                        for key,value in birth.items())
                        or any((key in metadata)!=(key in birth)or(key in selected_metadata)!=(key in birth)
                            for key in("basicBirth","basicBirthIdentity"))):
                    raise BasicSourceIntegrityError("Basic connected Root/MSS did not publish the actual original birth/identity provenance")
            core_path = self.store.path / generation["roles"]["core"]["path"]
            reader = BoundedTensorFile(core_path, chunk_bytes=65536)
            owners=self.snapshot._current_owners()
            for name, owner in owners:
                for key, value in owner._canonical():
                    spec = reader.specs.get(name + "." + key)
                    if (spec is None or spec.dtype != torch.uint8 or spec.shape != tuple(value.shape)
                            or _tensor_sha(core_path, spec, self._scratch) != dict(owner._canonical_digest)[key]):
                        raise BasicSourceIntegrityError("Basic saved root bytes differ from their actual canonical owner")
            controls_path = self.store.path / generation["roles"]["plasticity"]["path"]
            controls = BoundedTensorFile(controls_path, chunk_bytes=65536)
            if self.domain._connected_rng_bank is not None:
                from .basic_connected_rng import basic_connected_rng_bank
                bank=basic_connected_rng_bank(self.domain)
                rng_states=tuple(("state.basic_private_rng"if stream=="root"else"state.basic_connected_rng."+stream,generator.get_state())
                    for stream,generator in bank.generators.items())
            else:rng_states=((RNG_KEY,self.domain._rng_state()),)
            for key,state in rng_states:
                spec=controls.specs.get(key)
                if(spec is None or spec.dtype!=torch.uint8 or spec.shape!=tuple(state.shape)
                        or _tensor_sha(controls_path,spec,self._scratch).hex()!=_rng_sha(state)):
                    raise BasicSourceIntegrityError("Basic saved root omitted or changed an actual private RNG stream frontier")
            for entries,path_for,reader_for in((domain_record["controls"],core_path,reader),
                    (domain_record["activity"],controls_path,controls)):
                for item in entries:
                    spec=reader_for.specs.get(item["key"])
                    if(spec is None or str(spec.dtype)!=item["dtype"]or spec.shape!=tuple(item["shape"])
                            or spec.byte_count!=item["bytes"]
                            or _tensor_sha(path_for,spec,self._scratch).hex()!=item["sha256"]):
                        raise BasicSourceIntegrityError("Basic saved Root omitted/changed actual constructor, recurrent or memory DATA")
            for participant in participants:
                for name,value in participant.saved_activity().items():
                    spec=controls.specs.get(name)
                    owner=owners[0][1]
                    if(spec is None or spec.dtype!=value.dtype or spec.shape!=tuple(value.shape)
                            or _tensor_sha(controls_path,spec,self._scratch)!=owner._digest(value)):
                        raise BasicSourceIntegrityError("Basic root did not publish actual router/memory activity DATA")
            if _sha(path) != actual:
                raise BasicSourceIntegrityError("Basic actual root metadata changed during publication verification")
            self.snapshot._require_current(verify_bytes=True)
            if _data_sha(basic_domain_state_record(self.domain))!=_data_sha(domain_record):
                raise BasicSourceIntegrityError("Basic actual domain changed during selected saved-root readback")
            self._fate = BasicOuterFate(_KEY, self, self.snapshot, actual, pointer)
            self._unknown = False
            return self._fate
        except BaseException as error:
            self._unknown = True
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False

    def close(self):
        if self._closed:
            require_basic_outer_retired(self, self.brain, self.domain)
            return
        if self in _RETIREMENTS:
            self._finish_retirement()
            return
        self.require()
        if self._busy or self._pending_reserve or self.snapshot is not None and not self.snapshot._closed:
            raise BasicOwnerCleanupPending(self, RuntimeError("the exact Basic beforeimage still owns root settlement"))
        if self.snapshot is None:self.reconcile_publication()
        if self._unknown: raise BasicOwnerCleanupPending(self, RuntimeError("Basic root fate is still unknown"))
        self._busy = True
        try:
            if self._host is not None and not self._host.closed:
                if self.snapshot is None:self._host.close_unstarted(self)
                else:self._host.close()
            self._scratch = None
            if self._lease is not None:
                if self._host is None:self._lease.release()
                else:
                    with self._host.cleanup_callback():self._lease.release()
                self._lease = None
            _SCRATCH.pop(self, None)
        finally: self._busy = False
        # Resource retirement is known before the first metadata unlink. An
        # interrupted unlink can finish only this same private cleanup ACK.
        _RETIREMENTS[self] = (weakref.ref(self.brain), weakref.ref(self.domain), self.thread,
            None if self.snapshot is None else weakref.ref(self.snapshot))
        self._finish_retirement()

    def _finish_retirement(self):
        receipt = _RETIREMENTS.get(self)
        if (receipt is None or receipt[0]() is not self.brain or receipt[1]() is not self.domain
                or receipt[2] != self.thread or self.thread != threading.get_ident()
                or (None if receipt[3] is None else receipt[3]()) is not self.snapshot or self._busy or self._lease is not None
                or self._scratch is not None or self._pending_reserve or self._unknown):
            raise RuntimeError("Basic parent cleanup lost its exact retired resource receipt")
        brain, domain = self.brain, self.domain
        if (brain.__dict__.get("_basic_outer_fate_owner") not in (None, self)
                or domain._outer_owner not in (None, self)
                or _BY_BRAIN.get(brain) not in (None, self) or _BY_DOMAIN.get(domain) not in (None, self)):
            raise RuntimeError("Basic parent cleanup refuses another actual enclosing owner")
        brain.__dict__.pop("_basic_outer_fate_owner", None)
        domain._outer_owner = None
        _BY_BRAIN.pop(brain, None); _BY_DOMAIN.pop(domain, None)
        self._closed = True
        _CUSTODY.discard(self)
        require_basic_outer_retired(self, brain, domain)

    def retry_cleanup(self): self.close()


def prepare_basic_outer_owner(brain, domain):
    value = object.__new__(BasicOuterOwner)
    try:
        value.__init__(_KEY, brain, domain)
        return value
    except BaseException as operation:
        if value in _OWNERS:
            # A known quota refusal happened before any batch existed. End
            # only this issued parent's metadata custody so a later reviewed
            # allocation can retry; an unknown pre-return grant still refuses
            # close and stays reachable through the original owner.
            try: value.close()
            except BaseException as cleanup:
                failure = BasicOwnerCleanupPending(value, operation)
                failure.cleanup_error = cleanup
                raise failure from operation
        raise


__all__ = ["prepare_basic_outer_owner", "basic_outer_owner_for_brain", "basic_outer_owner_for_domain",
    "require_basic_outer_owner", "require_basic_outer_fate", "require_basic_outer_retired", "BasicOuterOwner", "BasicOuterFate"]
