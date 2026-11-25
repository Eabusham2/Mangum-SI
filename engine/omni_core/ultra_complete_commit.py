"""The existing Complete writer's actual component commit/Scope lifetime.

Not a serialized protocol, journal, Source or compute grant. A state is
prepared ONLY inside its real Complete owner's already-held save scopes.
Unknown selection retains those SAME scopes; resolution never creates a
Group, invokes Save/Load, samples, or replays an expired caller callback.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import threading
import weakref


_KEY = object()
_STATES, _RECEIPTS = weakref.WeakSet(), weakref.WeakSet()
_FIELD, _GROUP_FIELD = "_pending_complete_publication", "_complete_group_lifetime"
_PARENT_FIELDS = ("format", "version", "pointer", "metadataSha256")
_POINTER_FIELDS = ("format", "version", "owner", "generation", "revision", "manifestSha256")


def _closed_parent_shape(value):
    """O(fixed field count) shape check BEFORE any bound walk/encoding.

    No nested containers below pointer are legal, so a cycle or substituted
    history tree cannot cause metadata_bound/canonical to recurse or allocate.
    """
    if (type(value) is not dict or len(value) != len(_PARENT_FIELDS)
            or any(type(key) is not str or key not in _PARENT_FIELDS for key in value)
            or any(type(value[key]) is not (int if key == "version" else dict if key == "pointer" else str)
                for key in _PARENT_FIELDS)):
        raise ValueError("Complete Parent no longer has its original closed selector shape")
    pointer = value["pointer"]
    if (len(pointer) != len(_POINTER_FIELDS)
            or any(type(key) is not str or key not in _POINTER_FIELDS for key in pointer)
            or any(type(pointer[key]) is not (int if key in ("version", "revision") else str) for key in _POINTER_FIELDS)):
        raise ValueError("Complete Parent pointer no longer has its original closed scalar shape")


class UltraCompletePublicationPending(RuntimeError):
    def __init__(self, state, reason="actual Complete publication is not settled"):
        if type(state) is not UltraCompletePublicationState or state not in _STATES:
            raise ValueError("Complete pending status has no actual writer state")
        self.retirement_owner, self.state = state, state
        super().__init__(reason)


class UltraCompletePublicationDisposition:
    """Private actual component fate/cleanup receipt, never compute authority."""
    def __init__(self, key, state):
        if key is not _KEY or state not in _STATES: raise TypeError("Complete disposition needs its real preallocated state")
        # A retained receipt intentionally owns its exact pending state. After
        # cleanup ACK that state drops ALL Source/model/scope references, so
        # the same receipt survives as small historical DATA without either
        # pinning a loaded brain or losing its real origin when Group is gone.
        self._origin = state
        _RECEIPTS.add(self)

    @property
    def outcome(self): return self._state()._outcome
    @property
    def parent(self): return self._state()._require_parent_data()
    @property
    def publication_owner(self): return self._state().owner
    @property
    def global_root(self): return self._state().global_root
    @property
    def settled(self): return self._state().settled
    @property
    def caller_notification(self): return self._state().caller_notification
    @property
    def durable(self): return self._state().durable

    def _state(self):
        state = self._origin
        if (self not in _RECEIPTS or type(state) is not UltraCompletePublicationState
                or state not in _STATES or state.receipt is not self):
            raise ValueError("Complete disposition lost its actual original writer")
        return state


class CompletePublicationScope(ExitStack):
    """The ACTUAL single-owner ExitStack; unknown fate defers its exit."""
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def __exit__(self, kind, value, trace):
        state = pending_complete_publication(self.owner)
        if state is not None and state.scopes is not self:
            raise ValueError("single Complete scope found another original writer state")
        if state is not None and state.needs_scope():
            state.retain_scope(self)
            return False
        if state is not None:
            return state.exit_single_scope(kind, value, trace)
        return super().__exit__(kind, value, trace)


class UltraCompletePublicationState:
    def __init__(self, key, owner, *, group, scopes, early_sources, clock, paused_before,
            parent, metadata, pending, memory, live_clocks, register, last_receipt):
        if key is not _KEY: raise TypeError("Complete state needs its real writer issuer")
        from .ultra_complete_state import UltraCompleteState
        from .ultra_connected_complete import UltraConnectedCompleteState
        if type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) or owner._closed or not owner._busy:
            raise ValueError("Complete commit state has no actual active native owner")
        if owner.brain.__dict__.get("_ultra_complete_state_owner") is not owner:
            raise ValueError("Complete commit state belongs to another loaded brain")
        if group is not None:
            from .ultra_complete_group import UltraCompleteStateGroup
            if type(group) is not UltraCompleteStateGroup or not group.is_staging(owner):
                raise ValueError("Complete state needs its SAME original held Group stage")
            root_owner = group._root_owner
        else:
            if type(scopes) is not CompletePublicationScope or scopes.owner is not owner:
                raise ValueError("single Complete state needs its actual retained ExitStack")
            root_owner = owner
        if (type(parent) is not dict or type(metadata) is not dict or metadata.get("ultra_state") is not parent
                or type(register) is not dict or type(last_receipt) is not dict):
            raise ValueError("Complete state changed its prepared actual parent/registration")
        old = owner.__dict__.get(_FIELD)
        if old is not None: raise RuntimeError("an earlier actual Complete state still owns this writer")
        self._owner_ref, self._root_owner_ref = weakref.ref(owner), weakref.ref(root_owner)
        self._owner_hold, self._root_owner_hold = owner, root_owner
        self._global_role = owner is root_owner  # Derived from the actual original held stage, never a caller flag.
        self.group, self.scopes = group, scopes
        self.engine, self.thread = Path(owner.brain.engine_path).absolute(), threading.get_ident()
        self.parent, self.metadata, self.pending = parent, metadata, pending
        from .ultra_host_activity_state import canonical, metadata_bound
        # Small original Parent DATA only, pre-publish under the writer's
        # admitted metadata capture. Preserve the live selector's identity but
        # never let in-place edits change a historical component receipt.
        _closed_parent_shape(parent)
        self._parent_bound, self._parent_seal = metadata_bound(parent), canonical(parent)
        self.memory, self.live_clocks = memory, live_clocks
        self.checkpoint = owner.__dict__.get("_finalization_checkpoint_candidate")
        if self.checkpoint is not None:
            from .chat_finalization_checkpoint import UltraFinalizationCheckpointReceipt
            if (type(self.checkpoint) is not UltraFinalizationCheckpointReceipt
                    or self.checkpoint.owner is not owner or self.checkpoint._parent is not parent
                    or self.checkpoint._staged_group is not group):
                raise ValueError("Complete state changed its actual already-staged finalizer candidate")
        self._checkpoint_ref = None if self.checkpoint is None else weakref.ref(self.checkpoint)
        self._checkpoint_retention_ack = None
        self.register, self.last_receipt = register, last_receipt
        self.early_sources, self.clock, self.paused_before = early_sources, clock, paused_before
        self.observation, self.receipt = None, None
        self._acks = [False] * 7  # fixed receiver slots allocated BEFORE publication
        self._outcome, self.settled, self._closing = "prepared", False, False
        self._enclosing_abort = None
        self._enclosing_abort_pending = None
        self._initial_callback_called, self._initial_callback_ack = False, False
        self._scope_retained, self._normal_return_ack, self._registered = False, False, False
        self._selector, self._directory_selector, self._observers = None, None, ()
        self._scopes_exited, self._scopes_ack, self._early_ack = False, False, early_sources is None
        self._cleanup_error = None
        # The SAME producer's original file-accounting/fsync receivers. All
        # custody slots exist before any publisher admission/replacement.
        self._atomic = {"directory": None, "directoryIdentity": None, "descriptor": None,
            "final": None, "lower": None, "ledger": None, "token": None, "proof": None,
            "finalAck": False, "syncAck": False, "closeAck": False,
            "closeAttempted": False, "closeError": None}
        _STATES.add(self)
        self.receipt = UltraCompletePublicationDisposition(_KEY, self)
        owner.__dict__[_FIELD] = self  # Strong actual custody before publisher/admission callbacks.
        if group is not None: group._bind_publication(self)

    @property
    def global_root(self): return self._global_role
    @property
    def owner(self): return self._owner_ref()
    @property
    def root_owner(self): return self._root_owner_ref()
    @property
    def root(self):
        owner = self.owner
        return None if owner is None else owner.brain
    @property
    def caller_notification(self):
        return "acknowledged" if self._initial_callback_ack else "unknown" if self._initial_callback_called else "not-invoked"
    @property
    def durable(self):
        """Actual publisher final-accounting/platform-fsync ACK, DATA only."""
        return self._atomic["finalAck"] and self._atomic["syncAck"]

    def require_owner(self, owner):
        if (type(self) is not UltraCompletePublicationState or self not in _STATES
                or owner is not self.owner or threading.get_ident() != self.thread
                or owner is None or owner.brain.__dict__.get("_ultra_complete_state_owner") is not owner
                or Path(owner.brain.engine_path).absolute() != self.engine):
            raise ValueError("Complete resolution lost its SAME actual owner/thread")
        self._require_parent_data()
        return self

    def _require_parent_data(self):
        from .ultra_host_activity_state import canonical, metadata_bound
        _closed_parent_shape(self.parent)
        if metadata_bound(self.parent) > self._parent_bound or canonical(self.parent) != self._parent_seal:
            raise ValueError("original Complete Parent selector DATA was changed in place")
        return self.parent

    def bind_observation(self, observation):
        self.require_owner(self.owner)
        if self.observation is not None and self.observation is not observation:
            raise ValueError("Complete state cannot replace its original file observation")
        self.observation = observation

    def needs_scope(self):
        if self.settled or self._closing: return False
        if self._cleanup_error is not None or self._scope_retained: return True
        if self.observation is None or self.observation.proof() is None: return False
        fate = self.observation.fate()
        if fate == "unknown": return True
        if fate != "selected": return False
        proof = self.observation.proof()
        observers = self._observers or proof.observers
        return (not self._normal_return_ack or not all(self._acks) or not self.durable
            or not self._atomic["closeAck"] or any(not value.acknowledged for value in observers))

    def retain_scope(self, scopes):
        self.require_owner(self.owner)
        if scopes is not self.scopes: raise ValueError("Complete cannot retain a substituted serialization scope")
        self._scope_retained = True

    def _require_live(self):
        self.require_owner(self.owner)
        if not self.owner._busy: raise ValueError("Complete receiver scope already expired")
        if self.group is not None:
            if not self.group.is_staging(self.owner): raise ValueError("Complete resolution needs its retained original stage")

    def _capture_selector(self, proof):
        """Capture ONLY the still-live actual publisher's authenticated selector."""
        proof.require_original_parent(self.parent)
        if proof.root is not self.root or proof.publisher_owner is not self.owner:
            raise ValueError("Complete candidate has another actual Root/publisher")
        actual = os.fstat(proof.file)
        selector = actual.st_dev, actual.st_ino, actual.st_size, proof.expected[1]
        if self._selector is not None and self._selector != selector:
            raise ValueError("Complete state cannot substitute another file candidate")
        with self._directory() as directory:
            info = directory.stat()
            directory_selector = info.st_dev, info.st_ino
        proof.require_original_parent(self.parent)
        self._selector, self._directory_selector = selector, directory_selector
        self._observers = proof.observers  # Existing preallocated registrations, NOT new callback copies.

    def _directory(self):
        from .ultra_state_store import _Directory
        return _Directory.root(self.engine)

    def require_atomic_publisher(self, root, owner, engine, metadata):
        self._require_live()
        if (root is not self.root or owner is not self.owner or Path(engine).absolute() != self.engine
                or metadata is not self.metadata or metadata.get("ultra_state") is not self.parent):
            raise ValueError("atomic Complete producer substituted its prepared original state")
        return self

    @contextmanager
    def atomic_directory(self):
        """The original producer Directory, retained on selected/unknown tail."""
        self._require_live()
        directory = self._directory()
        try: yield directory
        finally:
            if self._atomic["directory"] is directory:
                self._finish_atomic_directory()
            else: directory.close()  # No real replace was armed with this FD.

    def arm_atomic_tail(self, directory, final, proof):
        self._require_live()
        from .ultra_state_store import _Directory
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        tail = self._atomic
        if (tail["directory"] is not None or self.observation is None or self.observation.proof() is not proof
                or type(directory) is not _Directory or directory.path.absolute() != self.engine
                or proof.root is not self.root or proof.publisher_owner is not self.owner
                or proof._metadata is not self.metadata or proof._metadata.get("ultra_state") is not self.parent
                or type(final) is not _PolicyResourceLease or type(final._lease) is not SharedAllocationLease):
            raise ValueError("atomic tail has no original producer/candidate/directory/final lease")
        proof._require_open(); proof._require_candidate(); proof._require_directory()
        lower = final._lease
        if (lower.kind != "spill" or lower.ledger is not self.owner.resources.policy.shared_ledger
                or type(lower.token) is not str or len(lower.token) != 32
                or any(character not in "0123456789abcdef" for character in lower.token)
                or lower.allocated or final.operation != "Ultra authoritative committed metadata"):
            raise ValueError("atomic tail final allocation is not the actual same-policy pending lease")
        info = directory.stat()
        tail.update(directory=directory, directoryIdentity=(info.st_dev, info.st_ino), descriptor=directory.fd,
            final=final, lower=lower, ledger=lower.ledger, token=lower.token, proof=proof)

    def _require_atomic_tail(self):
        self._require_live()
        from .ultra_state_store import _Directory
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        tail, directory = self._atomic, self._atomic["directory"]
        final, lower = tail["final"], tail["lower"]
        if (type(directory) is not _Directory or directory.path.absolute() != self.engine
                or type(final) is not _PolicyResourceLease or final._lease is not lower
                or type(lower) is not SharedAllocationLease or lower.kind != "spill"
                or lower.ledger is not tail["ledger"] or lower.token != tail["token"]
                or lower.ledger is not self.owner.resources.policy.shared_ledger
                or final.operation != "Ultra authoritative committed metadata"):
            raise ValueError("atomic tail changed its original directory/final-ledger ownership")
        if directory.fd != tail["descriptor"]:
            raise UltraCompletePublicationPending(self, "original atomic directory no longer has its held descriptor")
        info, named = directory.stat(), self.engine.lstat()
        if ((info.st_dev, info.st_ino) != tail["directoryIdentity"]
                or (named.st_dev, named.st_ino) != tail["directoryIdentity"]):
            raise UltraCompletePublicationPending(self, "original atomic directory is no longer CURRENT")
        return tail

    def acknowledge_atomic_tail(self):
        """Retry ONLY exact original disk receivers, never Save/neural work."""
        if self.durable:
            self._finish_atomic_directory()
            return
        tail = self._require_atomic_tail()
        self.require_current()
        if not tail["finalAck"]:
            # SharedAllocationLease.commit_spill retains this same token and
            # deduplicates its actual file identity. A lost return is retried
            # on the SAME object/token, never a replacement reservation.
            tail["final"].commit(path=self.engine / "brain.json")
            self.require_current()
            tail["finalAck"] = True
        if not tail["syncAck"]:
            tail["directory"].fsync()
            self.require_current()
            tail["syncAck"] = True
        self._finish_atomic_directory()

    def _finish_atomic_directory(self):
        tail, directory = self._atomic, self._atomic["directory"]
        if directory is None or tail["closeAck"]: return
        fate = self.observation.resolve_fate()
        if fate == "unknown" or fate == "selected" and not self.durable: return
        # A close return fault AFTER the real Directory cleared its FD may be
        # acknowledged by that original idempotent close. An ambiguous syscall
        # failure with the old numeric FD retained is NOT a cleanup success.
        if tail["closeError"] is not None and directory.fd is not None:
            raise UltraCompletePublicationPending(self, "atomic directory close fate remains uncertain")
        tail["closeAttempted"] = True
        try: directory.close()
        except BaseException as error:
            tail["closeError"] = error
            raise
        tail["closeAck"] = True
        tail["closeError"] = None

    def require_current(self):
        """CURRENT name/FD/raw selector, NOT the historical FILE receipt flag.

        The publisher may already have ACKed/released its FILE proof. This
        bounded re-open therefore compares the original authenticated selector
        under the SAME engine-directory identity, without JSON reparsing.
        Metadata capture's existing lease remains held until these scopes exit.
        """
        self.require_owner(self.owner)
        if self._selector is None:
            raise UltraCompletePublicationPending(self, "Complete has not authenticated its original selected file")
        from .ultra_complete_state import _disk_head
        with self._directory() as directory:
            info = directory.stat()
            if (info.st_dev, info.st_ino) != self._directory_selector:
                raise UltraCompletePublicationPending(self, "Complete engine directory was replaced")
            before = directory.stat("brain.json")
            current = _disk_head(directory)
            after, final_directory = directory.stat("brain.json"), directory.stat()
        if (current is None or (*current[:3], current[3].hex()) != self._selector
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                or (after.st_dev, after.st_ino, after.st_size) != self._selector[:3]
                or (final_directory.st_dev, final_directory.st_ino) != self._directory_selector):
            raise UltraCompletePublicationPending(self, "the original Complete candidate is not CURRENT selected metadata")
        return self

    def known_replacement(self):
        self.owner._committed = True  # Actual publisher's known-commit latch FIRST.
        self._outcome = "selected"
        self._apply_selected()

    def _apply_selected(self):
        self._require_live()
        proof = None if self.observation is None else self.observation.proof()
        if proof is None: raise UltraCompletePublicationPending(self, "Complete has no actual prepared file witness")
        self._capture_selector(proof)
        self.require_current()
        from .chat_finalization_checkpoint import acknowledge_replaced_finalization_checkpoint
        from .ultra_execution_checkpoint import acknowledge_complete_parent
        from .ultra_complete_pending import publish_idle_reference
        if not self._acks[0]:
            acknowledge_replaced_finalization_checkpoint(self.owner); self._acks[0] = True
        if not self._acks[1]:
            self.root.__dict__["ultra_state_manifest"] = self.parent; self._acks[1] = True
        if not self._acks[2]:
            acknowledge_complete_parent(self.pending, self.owner, group=self.group); self._acks[2] = True
        if not self._acks[6]:
            # In inherited resuspension the pending capsule belongs to the
            # CHILD, so root pending_source may be None. Replacement-known is
            # NOT the candidate's real retained-checkpoint ACK. Always settle
            # the captured actual Root candidate in this SAME live Group.
            retained = None if self.checkpoint is None else self.checkpoint.committed(self.owner, group=self.group)
            if self._checkpoint_retention_ack is not None and retained is not self._checkpoint_retention_ack:
                raise ValueError("Complete checkpoint retention changed its original actual receiver")
            self._checkpoint_retention_ack = retained
            self._acks[6] = True
        if not self._acks[3]:
            publish_idle_reference(self.root, proof.metadata); self._acks[3] = True
        if not self._acks[4]:
            self.memory.mark_committed(); self._acks[4] = True
        if not self._acks[5]:
            self.live_clocks.mark_committed(); self._acks[5] = True
        self._outcome = "selected"

    def observed(self, proof):
        self.require_owner(self.owner)
        if self.observation is None or self.observation.proof() is not proof:
            raise ValueError("Complete observer substituted its original file witness")
        if not all(self._acks): self._apply_selected()
        else: self.require_current()
        return self.receipt

    def register_component(self):
        self.require_owner(self.owner)
        if self.group is not None:
            self.group._register_publication(self)
        self._registered = True

    def require_checkpoint_ack(self, candidate):
        """Fixed original checkpoint-retention ACK DATA, not Source authority.

        The weak identity was captured BEFORE publication. After real cleanup
        the state keeps no checkpoint/Scope/model reference, while an actor
        still holding its original candidate can correlate this seventh ACK.
        Replacement-known/error flags never satisfy this boundary.
        """
        self.require_owner(self.owner)
        if (candidate is None or self._checkpoint_ref is None or self._checkpoint_ref() is not candidate
                or not self._acks[6] or self.receipt._state() is not self):
            raise ValueError("Complete has no acknowledged original checkpoint-retention receiver for this candidate")
        return self.receipt

    def normal_return(self):
        self.require_owner(self.owner)
        if (not all(self._acks) or not self.observation.acknowledged or not self._registered
                or not self.durable or not self._atomic["closeAck"]):
            raise UltraCompletePublicationPending(self, "Complete normal return lacks its actual receiver/registration ACKs")
        self.owner.last_receipt = self.last_receipt
        self._normal_return_ack = True

    def initial_callback(self, callback):
        """Original normal-return path only; NEVER invoked by a resolver."""
        if callback is None: return
        self._require_live()
        if self._initial_callback_called:
            if not self._initial_callback_ack: raise UltraCompletePublicationPending(self, "original caller callback ACK is unknown")
            return
        self._initial_callback_called = True
        callback()
        self._initial_callback_ack = True

    def resolve(self, owner):
        self.require_owner(owner)
        if self.settled: return self.receipt
        if self._cleanup_error is not None:
            raise UltraCompletePublicationPending(self, "original serialization cleanup has no acknowledged retirement")
        if self.observation is None: raise UltraCompletePublicationPending(self)
        fate = self.observation.resolve_fate()
        if fate == "unknown": raise UltraCompletePublicationPending(self)
        if fate in ("old", "not-attempted"):
            self._outcome = "old"
            return self.receipt
        self.owner._committed = True
        if not all(self._acks): self._apply_selected()
        else: self.require_current()
        self.acknowledge_atomic_tail()
        # Caller may now reconcile only its OWN fixed known-fate latches.
        # Generic callbacks are never replayed, and data observers wait until
        # explicit settle() so they cannot outrun that original actor.
        return self.receipt

    def settle(self, owner):
        """First settle checks CURRENT, then actual original cleanup.

        An already-settled return is ONLY fixed historical cleanup DATA. A
        subsequent forward independently needs its current Root/Source and
        descriptor-parent guards; this receipt never authorizes that work.
        """
        disposition = self.resolve(owner)
        if self.settled: return disposition
        if self._outcome == "selected":
            for observer in self._observers: observer.retry_notification()
            self.register_component()
        else: self._finish_atomic_directory()
        if self.group is not None:
            self.group._settle_publication(self)
        else:
            if not self._scopes_exited: self.exit_single_scope(None, None, None)
            self.finish_single_exit()
        return disposition

    def exit_single_scope(self, kind, value, trace):
        self.require_owner(self.owner)
        if self.group is not None or self._scopes_exited:
            raise ValueError("single Complete serialization exit was repeated or substituted")
        if self._outcome == "selected":
            try: self.require_current()
            except BaseException:
                self._scope_retained = True
                raise
        self._closing = True
        try:
            result = ExitStack.__exit__(self.scopes, kind, value, trace)
            self._scopes_ack = True
            return result
        except BaseException as error:
            self._cleanup_error = error
            raise
        finally:
            self._scopes_exited = True
            self._closing = False

    def finish_single_exit(self):
        self.require_owner(self.owner)
        if self.settled: return self.receipt
        if self.group is not None or not self._scopes_ack or self._cleanup_error is not None:
            raise UltraCompletePublicationPending(self, "original Complete scope cleanup ACK remains uncertain")
        owner = self.owner
        try:
            if self.clock is not None and not self.paused_before:
                self.clock.resume(); self.clock = None
            if not self._early_ack:
                self.early_sources.close(); self._early_ack = True
            owner._busy = False
            owner.retry_cleanup()
        except BaseException as error:
            owner._busy = True
            self._cleanup_error = error
            raise
        if self._outcome == "prepared": self._outcome = "old"
        self._settled()
        return self.receipt

    def _settled(self):
        """Only after the original serialization/resource cleanup RETURN ACK."""
        owner = self.owner
        self.settled = True
        if owner.__dict__.get(_FIELD) is self: owner.__dict__.pop(_FIELD)
        # Receipts keep small DATA + weak original identity; not expired Source,
        # bound observer callbacks, metadata captures, or serialization scopes.
        self.metadata = self.pending = self.memory = self.live_clocks = None
        self.checkpoint = self._checkpoint_retention_ack = None
        self.register = self.scopes = self.early_sources = self.clock = None
        self.observation = None
        self._observers = ()
        for field in ("directory", "final", "lower", "ledger", "proof", "closeError"):
            self._atomic[field] = None
        self.group = self._owner_hold = self._root_owner_hold = None


def prepare_complete_publication(owner, **values):
    return UltraCompletePublicationState(_KEY, owner, **values)


def pending_complete_publication(owner):
    from .ultra_complete_state import UltraCompleteState
    from .ultra_connected_complete import UltraConnectedCompleteState
    if type(owner) not in (UltraCompleteState, UltraConnectedCompleteState): raise ValueError("Complete lookup needs an actual native owner")
    state = owner.__dict__.get(_FIELD)
    if state is None:
        group = owner.__dict__.get(_GROUP_FIELD)
        if group is not None:
            from .ultra_complete_group import UltraCompleteStateGroup
            if type(group) is not UltraCompleteStateGroup:
                raise ValueError("Complete routing found another group lifetime")
        state = None if group is None else group._pending_state(owner)
    if state is not None and (type(state) is not UltraCompletePublicationState or state not in _STATES):
        raise ValueError("Complete owner holds a foreign pending state")
    return state


def complete_publication_state(owner, *, group):
    return group.publication_state(owner)


def require_complete_publication_disposition(value, owner, *, global_root=True, settled=True, durable=False):
    """Require actual component fate/cleanup DATA, NOT current compute/effect.

    Keyword booleans are REQUIRE predicates, never role/settlement issuance.
    Even a settled receipt does not prove a NEW operation's current Parent.
    """
    if type(global_root) is not bool or type(settled) is not bool or type(durable) is not bool:
        raise TypeError("Complete disposition requirements must be explicit predicates")
    if type(value) is not UltraCompletePublicationDisposition or value not in _RECEIPTS:
        raise ValueError("Complete disposition has no actual component issuer")
    state = value._state().require_owner(owner)
    if (state._outcome not in ("old", "selected") or state._outcome == "selected" and not all(state._acks)
            or global_root and not state.global_root or settled and not state.settled):
        raise ValueError("Complete disposition does not satisfy the required GLOBAL/settled actual fate")
    if durable and not state.durable:
        raise ValueError("Complete disposition lacks the actual original publisher's final-accounting/fsync ACK")
    return value


__all__ = ["UltraCompletePublicationState", "UltraCompletePublicationDisposition", "UltraCompletePublicationPending",
    "CompletePublicationScope", "prepare_complete_publication", "pending_complete_publication", "complete_publication_state",
    "require_complete_publication_disposition"]
