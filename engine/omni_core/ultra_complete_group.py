"""Held exact component saves beneath one complete2 global publication."""
from __future__ import annotations
from contextlib import ExitStack, contextmanager
import threading
import weakref


class UltraCompleteStateGroup:
    """Actual owner/receipt custody; this object is never serialized as proof."""
    def __init__(self, owners):
        from .ultra_complete_state import UltraCompleteState
        from .ultra_connected_complete import UltraConnectedCompleteState
        owners = tuple(owners)
        if not owners or any(type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) for owner in owners) or len({id(owner) for owner in owners}) != len(owners):
            raise ValueError("complete group needs unique actual native component checkpoint owners")
        policy = owners[0].resources.policy
        if any(owner.resources.policy is not policy for owner in owners):
            raise ValueError("complete group cannot give child components independent RCC allowances")
        # Actual resuspension legitimately stages path children FIRST. Global
        # role comes from the unique real connected ownership closure, never
        # caller booleans or the order in which component saves happen.
        roots = [owner for owner in owners if set(
            UltraConnectedCompleteState.all_owners(owner) if type(owner) is UltraConnectedCompleteState else (owner,)) == set(owners)]
        if len(roots) != 1:
            raise ValueError("Complete group has no unique actual all-component Root owner")
        self.owners, self.policy = owners, policy
        self.stack, self.records, self.accepted, self.receipts = None, {}, {}, {}
        self.thread, self.active, self._staging, self._clocks = threading.get_ident(), False, None, set()
        self.activity_ids, self._stage_stack = set(), []
        self.clocks = {}
        self._publications = weakref.WeakKeyDictionary()
        self._root_owner, self._root_owner_ref = roots[0], weakref.ref(roots[0])
        self._pending_publication = None
        self._close_error, self._closing = None, False
        self._stack_ack = False

    def require_owner(self, owner):
        if not self.active or self.thread != threading.get_ident() or owner not in self.owners or self.stack is None:
            raise ValueError("complete component requires its exact active all-source group")

    def is_staging(self, owner):
        self.require_owner(owner)
        return self._staging is owner

    def __enter__(self):
        if self.active or self.stack is not None: raise RuntimeError("complete group cannot be reentered")
        self.stack = ExitStack()
        try:
            from .ultra_complete_abort import bind_complete_group_beforeimage
            bind_complete_group_beforeimage(self)
            for owner in sorted(self.owners, key=id):
                self.stack.enter_context(owner._lock)
                if owner._closed or owner._busy: raise RuntimeError("complete component is closed or already publishing")
                owner.retry_cleanup()
                if owner.__dict__.get("_complete_group_lifetime") is not None:
                    raise RuntimeError("complete component retains another original group lifetime")
                owner._busy = True
                owner.__dict__["_complete_group_lifetime"] = self
                self.stack.callback(owner.retry_cleanup)
                self.stack.callback(setattr, owner, "_busy", False)
            from .ultra_live_clock import complete_live_clock_source
            for owner in sorted(self.owners, key=id):
                self.clocks[id(owner)] = complete_live_clock_source(self.stack, owner.brain)
            # Accepted source serialization owns read leases. Capture it
            # before taking exclusive native snapshot gates, while keeping
            # every real source owner/fence alive through the global CAS.
            from .ultra_working_continuation import working_owner
            from .ultra_working_state import capture_working_state
            domains = {}
            for owner in self.owners:
                accepted = working_owner(owner.brain, create=False)
                boundary, state = None, None
                if accepted is not None:
                    self.activity_ids.update(accepted.owned_activity_ids())
                    boundary = self.stack.enter_context(accepted.save_boundary())
                    state = self.stack.enter_context(capture_working_state(boundary, resources=owner.resources.hooks(),
                        chunk_bytes=owner.host_store.chunk_bytes))
                self.accepted[id(owner)] = accepted, boundary, state
                from .ultra_complete_pending import pending_source
                pending = pending_source(owner.brain)
                if pending is not None:
                    self.activity_ids.update(pending.owned_activity_ids())
                live = owner.brain.__dict__.get("_ultra_live_host_snapshot")
                if live is not None:
                    from .ultra_live_host_snapshot import UltraLiveHostSnapshot
                    if (type(live) is not UltraLiveHostSnapshot or all(record.brain is not owner.brain for record in live.records)
                            or live.policy is not self.policy):
                        raise ValueError("component group found foreign live-host rollback activity custody")
                    self.activity_ids.update(live.owned_activity_ids())
                domain = owner.host.result.registry_domain
                for actual in getattr(domain, "domains", (domain,)): domains[id(actual)] = actual
            for identity, domain in sorted(domains.items()):
                self.receipts[identity] = self.stack.enter_context(domain._execution_gate.exclusive("snapshot"))
            self.active = True
            return self
        except BaseException:
            self.stack.close(); self.stack = None
            for owner in self.owners:
                if owner.__dict__.get("_complete_group_lifetime") is self:
                    owner.__dict__.pop("_complete_group_lifetime")
            from .ultra_complete_abort import release_complete_group_beforeimage
            release_complete_group_beforeimage(self)
            raise

    @contextmanager
    def component_scope(self, owner):
        self.require_owner(owner)
        child = self.stack.enter_context(ExitStack())
        yield child  # Child contexts deliberately close only with this group.

    def source(self, owner):
        self.require_owner(owner)
        return self.accepted[id(owner)]

    def clock_source(self, owner):
        self.require_owner(owner)
        return self.clocks[id(owner)]

    def resume_clock_after_close(self, owner, clock):
        self.require_owner(owner)
        if id(clock) not in self._clocks:
            self._clocks.add(id(clock)); self.stack.callback(clock.resume)

    def register(self, owner, *, state, metadata, parent, neural_boundary, memory_boundary, validate):
        self.require_owner(owner)
        if owner in self.records or not self.is_staging(owner): raise RuntimeError("complete component group published twice or outside its stage")
        self.records[owner] = {"state": state, "metadata": metadata, "parent": parent,
            "neuralBoundary": neural_boundary, "memoryBoundary": memory_boundary, "validate": validate}

    def _bind_publication(self, state):
        from .ultra_complete_commit import UltraCompletePublicationState, pending_complete_publication
        if (type(state) is not UltraCompletePublicationState or state.group is not self
                or pending_complete_publication(state.owner) is not state or not self.is_staging(state.owner)
                or state.root_owner is not self._root_owner):
            raise ValueError("Complete publication is not THIS actual group's original stage")
        if state.owner in self._publications:
            raise ValueError("one actual Group stage cannot substitute another candidate")
        self._publications[state.owner] = state

    def publication_state(self, owner):
        """THIS Group's original state on success OR failure; never last_receipt."""
        if threading.get_ident() != self.thread:
            raise ValueError("Complete state lookup moved from its original thread")
        state = self._publications.get(owner)
        if state is not None: state.require_owner(owner)
        elif self.active: self.require_owner(owner)
        else: raise ValueError("this Complete group never prepared that owner's publication")
        return state

    def _pending_state(self, owner):
        """Routing ONLY, including retained cleanup after live scopes expired."""
        if (threading.get_ident() != self.thread or owner not in self.owners
                or owner.__dict__.get("_complete_group_lifetime") is not self):
            raise ValueError("pending Complete routing has another original Group owner")
        return self._pending_publication

    def _register_publication(self, state):
        self.require_owner(state.owner)
        if self._publications.get(state.owner) is not state:
            raise ValueError("Complete registration lost its original Group candidate")
        previous = self.records.get(state.owner)
        if previous is not None and previous is not state.register:
            raise ValueError("Complete source registration belongs to another candidate")
        if previous is None:
            if not self.is_staging(state.owner):
                raise ValueError("new Complete registration requires its original still-held stage")
            self.records[state.owner] = state.register

    def _retained_state(self, *, failed=False, exiting=False):
        if self._pending_publication is not None: return self._pending_publication
        for state in self._publications.values():
            if state.needs_scope(): return state
        # A successful private component is NOT the global Root. If the
        # enclosing frame failed before Root publication, retain the ORIGINAL
        # stack rather than inventing a parent frame or undoing its child file.
        if (failed or exiting) and self._root_owner not in self.records:
            for state in self._publications.values():
                if state._outcome == "selected": return state
        return None

    def stage(self, owner, *, commit_callback=None):
        self.require_owner(owner)
        if commit_callback is not None and not callable(commit_callback): raise TypeError("complete group commit callback must be callable")
        if owner in self._stage_stack or owner in self.records: raise RuntimeError("complete group stage is cyclic or repeated")
        if self._pending_publication is not None:
            raise RuntimeError("Complete group retains its original unresolved stage")
        previous = self._staging
        self._stage_stack.append(owner)
        self._staging = owner
        failed = False
        try: return owner.save_checkpoint(_group=self, commit_callback=commit_callback)
        except BaseException:
            failed = True
            raise
        finally:
            retained = self._retained_state(failed=failed)
            if retained is not None:
                self._pending_publication = retained
            else:
                if not self._stage_stack or self._stage_stack[-1] is not owner:
                    raise RuntimeError("Complete stage lifetime lost its original frame")
                self._stage_stack.pop(); self._staging = previous

    def validate(self):
        if not self.active or self.thread != threading.get_ident(): raise RuntimeError("complete group source validation has expired")
        for record in self.records.values(): record["validate"]()
        return True

    def _settle_publication(self, state):
        from .ultra_complete_commit import UltraCompletePublicationPending
        self.require_owner(state.owner)
        if self._publications.get(state.owner) is not state:
            raise ValueError("Complete resolver substituted another group's actual state")
        if self._close_error is not None:
            raise UltraCompletePublicationPending(state, "original Group cleanup ACK remains uncertain")
        root_state = self._publications.get(self._root_owner)
        selected_children = any(value._outcome == "selected" and not value.global_root
            for value in self._publications.values())
        if (not state.global_root or root_state is None
                or state._outcome == "old" and selected_children):
            from .ultra_complete_abort import settle_bound_complete_enclosing_abort
            if settle_bound_complete_enclosing_abort(self, state) is not None: return
            raise UltraCompletePublicationPending(state,
                "private child selected/global Root unpublished: original enclosing abort is not yet qualified")
        for value in self._publications.values():
            if value._outcome == "selected":
                if not all(value._acks) or any(not observer.acknowledged for observer in value._observers):
                    raise UltraCompletePublicationPending(value, "an original component ACK is still pending")
                value.require_current()
        self._close_original_group()

    def _close_original_group(self):
        self._drain_original_group()
        self._finish_original_group()

    def _drain_original_group(self):
        # ExitStack consumes its original contexts once. A failed cleanup is
        # retained, never called success merely because the stack is empty.
        if self._stack_ack: return
        if self._close_error is not None: raise self._close_error
        self._closing = True
        try:
            self.stack.close()
        except BaseException as error:
            self._close_error = error
            for state in self._publications.values(): state._cleanup_error = error
            self._pending_publication = self._publications.get(self._root_owner)
            if self._pending_publication is None:
                self._pending_publication = next(iter(self._publications.values()), None)
            for owner in self.owners: owner._busy = True
            self.active = False  # The drained contexts are NOT live permissions.
            raise
        else:
            self._stack_ack, self.active = True, False
        finally: self._closing = False

    def _finish_original_group(self):
        if not self._stack_ack or self._close_error is not None:
            raise RuntimeError("original Group scopes have no cleanup return ACK")
        from .ultra_complete_abort import release_complete_group_beforeimage
        release_complete_group_beforeimage(self)
        for state in self._publications.values():
            if state._outcome == "prepared": state._outcome = "old"
            state._settled()
        for owner in self.owners:
            owner._busy = False
            if owner.__dict__.get("_complete_group_lifetime") is self:
                owner.__dict__.pop("_complete_group_lifetime")
        self.active, self.stack, self._staging = False, None, None
        self.records.clear(); self.accepted.clear(); self.receipts.clear(); self.clocks.clear()
        self.activity_ids.clear(); self._stage_stack.clear()
        self.owners, self._root_owner, self._pending_publication = (), None, None
        self.policy = None
        self._clocks.clear()

    def __exit__(self, kind, value, trace):
        from .ultra_complete_abort import note_complete_group_exit
        note_complete_group_exit(self)
        retained = self._retained_state(failed=kind is not None, exiting=True)
        if retained is not None:
            self._pending_publication = retained
            return False  # SAME Group/ExitStack/stage remain strongly owned.
        try:
            for state in self._publications.values():
                if state._outcome == "selected": state.require_current()
        except BaseException:
            self._pending_publication = state
            raise
        self._close_original_group()
        return False


__all__ = ["UltraCompleteStateGroup"]
