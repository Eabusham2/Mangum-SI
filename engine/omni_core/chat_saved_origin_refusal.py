"""A closed pre-decode refusal, not authority to use or discard saved state.

Selectors/nonce come only from Main's already-authenticated saved-origin
capability. Echoing them here is NOT an independent native hash attestation.
The actual serial handler proves only its lexical pre-source/pre-finisher
phase and acknowledged cleanup of its own metadata reservations. Main must
still correlate the live RPC/child/capability and revalidate its held files.
"""
from __future__ import annotations

from pathlib import Path
import re
import threading
import weakref

from .persistence import read_json


_KEY = object()
_ATTEMPTS = weakref.WeakSet()
_SLOT = "_chat_saved_origin_refusal_attempt"
_STORE_SLOT = "_saved_origin_refusal_attempt"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_CHECKPOINT = re.compile(r"[a-f0-9]{32}\Z")
_FIELDS = frozenset(("format", "version", "attemptNonce", "brainId", "checkpointId", "sourceParentSha256", "manifestSha256"))
_SOURCE_SLOTS = ("_chat_output_request", "_chat_output_pending_finalization", "_chat_output_delivery",
    "_chat_output_checkpoint_settlement", "_native_chat_finalization_cursor", "_chat_finalization_restore_source",
    "_chat_finalization_direct_source", "_chat_output_materialization_retirements", "_chat_output_active_materialization",
    "_connected_execution_active", "_ultra_retained_inherited_execution_session", "_connected_execution_session")


class _MetadataLease:
    def __init__(self, key, owner, lease):
        if key is not _KEY: raise ValueError("saved-source metadata needs its actual reservation owner")
        self.owner, self.lease = owner, lease
        self.closed, self._exit = False, None

    def __enter__(self):
        self.owner.require()
        return self.lease.__enter__()

    def __exit__(self, kind, value, traceback):
        self._exit = kind, value, traceback
        result = self.lease.__exit__(kind, value, traceback)
        self.closed, self._exit = True, None
        self.owner.leases.remove(self)
        self.lease = None
        return result


class SavedOriginRefusalAttempt:
    def __init__(self, key, worker, brain, params, request_id):
        from .offload import ResourcePolicy
        value = params.get("savedOriginAttempt")
        if (key is not _KEY or type(value) is not dict or set(value) != _FIELDS
                or value["format"] != "omni-chat-saved-origin-attempt" or type(value["version"]) is not int or value["version"] != 1
                or any(type(value[name]) is not str or not _SHA.fullmatch(value[name])
                    for name in ("attemptNonce", "sourceParentSha256", "manifestSha256"))
                or type(value["brainId"]) is not str or not _ID.fullmatch(value["brainId"])
                or type(value["checkpointId"]) is not str or not _CHECKPOINT.fullmatch(value["checkpointId"])
                or value["brainId"] != brain.brain_id or value["brainId"] != params.get("brainId")
                or value["checkpointId"] != params.get("checkpointId")
                or type(request_id) is not str or not _ID.fullmatch(request_id)
                or not isinstance(brain.resource_policy, ResourcePolicy)):
            raise ValueError("saved-source attempt changed its closed actual resume selector")
        self.worker, self.brain, self.request_id = worker, brain, request_id
        self.policy, self.thread = brain.resource_policy, threading.get_ident()
        self.manager, self.engine = self.policy.device_resources, Path(brain.engine_path)
        self.selectors = dict(value)
        self.store, self.leases, self.reserve_unresolved = None, [], False
        self.returning_lease = None
        self.state = "prefix"
        _ATTEMPTS.add(self)
        self.require()
        if brain.__dict__.get(_SLOT) is not None:
            raise ValueError("the previous saved-source metadata attempt still owns cleanup")
        brain.__dict__[_SLOT] = self

    def require(self):
        with self.worker._active_request_lock: active = self.worker._active_request
        if (type(self) is not SavedOriginRefusalAttempt or self not in _ATTEMPTS or self.state != "prefix"
                or threading.get_ident() != self.thread or self.worker.worker_role != "neural"
                or active != ("resume_chat", self.request_id) or self.worker.brains.get(self.brain.brain_id) is not self.brain
                or self.brain.resource_policy is not self.policy or self.policy.device_resources is not self.manager
                or Path(self.brain.engine_path) != self.engine or self.brain.brain_id != self.selectors["brainId"]
                or any(self.brain.__dict__.get(name) for name in _SOURCE_SLOTS)):
            raise ValueError("saved-source refusal has no actual pre-source serial request owner")
        return self

    def bind_store(self, store):
        from .execution_checkpoint import ExecutionCheckpointStore
        self.require()
        if (type(store) is not ExecutionCheckpointStore or self.store is not None or store.policy is not self.policy
                or store.brain_id != self.brain.brain_id or store.engine != self.engine
                or store.__dict__.get(_STORE_SLOT) is not None or store.__dict__.get("_finalization_source_permit") is not None):
            raise ValueError("saved-source prefix has another actual metadata store")
        self.store = store
        store.__dict__[_STORE_SLOT] = self

    def read_metadata(self, store, path):
        self.require()
        if store is not self.store or store.__dict__.get(_STORE_SLOT) is not self:
            raise ValueError("saved-source metadata escaped its actual prefix")
        if path.is_symlink() or not path.is_file():
            raise ValueError("native execution metadata is not a regular file")
        # A throwing reserve may retain an actual token before returning it.
        # Such an unknown fate NEVER becomes a no-source/settled witness.
        self.reserve_unresolved = True
        try:
            lease = self.policy.reserve_ram(path.stat().st_size * 12 + 65536, "native continuation metadata")
        except BaseException as error:
            error.retirement_owner = self
            raise
        self.returning_lease = lease  # Existing slot BEFORE wrapper/list allocation.
        owned = _MetadataLease(_KEY, self, lease)
        self.leases.append(owned)
        self.returning_lease = None
        self.reserve_unresolved = False
        with owned:
            return read_json(path)

    def refusal(self, error):
        # OSError/resource/unknown failures are deliberately not a settled
        # validation refusal, even when they occurred before the decoder.
        if not isinstance(error, ValueError) or self.reserve_unresolved or self.returning_lease is not None or self.leases:
            return None
        seen, current = set(), error
        while current is not None:
            if id(current) in seen or len(seen) >= 16: return None
            seen.add(id(current))
            if getattr(current, "retirement_owner", None) is not None: return None
            current = current.__cause__ or current.__context__
        try: self.require()
        except (ValueError, RuntimeError): return None
        row = self.selectors
        return {"format": "omni-chat-saved-origin-refusal", "version": 1, "attemptNonce": row["attemptNonce"],
            "requestId": self.request_id, "method": "resume_chat", "brainId": row["brainId"],
            "checkpointId": row["checkpointId"], "sourceParentSha256": row["sourceParentSha256"],
            "manifestSha256": row["manifestSha256"], "stage": "before-source-and-finisher", "cleanup": "settled"}

    def finish_prefix(self):
        if self not in _ATTEMPTS: raise ValueError("saved-source prefix has no actual issued attempt")
        if self.reserve_unresolved or self.returning_lease is not None or self.leases:
            self.state = "cleanup-pending"
            # Keep the actual reservation/attempt, not a guessed closed flag.
            # There is no refusal witness or permission for another request.
            return False
        if self.store is not None and self.store.__dict__.get(_STORE_SLOT) is self:
            self.store.__dict__.pop(_STORE_SLOT)
        if self.brain.__dict__.get(_SLOT) is self: self.brain.__dict__.pop(_SLOT)
        self.state = "closed"
        self.store = None
        return True

    def retry_cleanup(self):
        """Exact owned reservation exits only; no read, decode or new attempt."""
        if self not in _ATTEMPTS or threading.get_ident() != self.thread:
            raise ValueError("saved-source cleanup has no original serial owner")
        if self.state == "closed": return
        if self.reserve_unresolved and self.returning_lease is None:
            error = RuntimeError("saved-source reservation return fate is unresolved")
            error.retirement_owner = self
            raise error
        if self.returning_lease is not None:
            owned = _MetadataLease(_KEY, self, self.returning_lease)
            self.leases.append(owned)
            self.returning_lease, self.reserve_unresolved = None, False
        for owned in tuple(self.leases):
            owned.__exit__(*(owned._exit or (None, None, None)))
        self.finish_prefix()


def saved_origin_refusal_attempt(worker, brain, params, request_id):
    if "savedOriginAttempt" not in params: return None
    return SavedOriginRefusalAttempt(_KEY, worker, brain, params, request_id)


def read_saved_origin_metadata(attempt, store, path):
    if type(attempt) is not SavedOriginRefusalAttempt or attempt not in _ATTEMPTS:
        raise ValueError("metadata reader cannot use an arbitrary refusal callback")
    return attempt.read_metadata(store, path)


def require_no_pending_saved_origin_refusal(brain):
    attempt = brain.__dict__.get(_SLOT)
    if attempt is None: return
    if type(attempt) is not SavedOriginRefusalAttempt or attempt not in _ATTEMPTS:
        raise ValueError("saved-source cleanup has no actual private owner")
    error = RuntimeError("the original saved-source metadata cleanup remains unresolved")
    error.retirement_owner = attempt
    raise error
