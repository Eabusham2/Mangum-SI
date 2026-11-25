"""Prepaid source transactions over the actual connected native brain.

The six registered destinations, every preserved plain-memory object, actual
accepted working owners and their SQLite services share one rollback fate.
This is not a legacy sparse overlay, shallow brain copy, or global RNG scope.
Retaining a beforeimage does not retain a compute lease across tool waits.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import threading
import uuid
import sys
import weakref

from .ultra_connected_host import UltraConnectedBrainHost
from .ultra_native_brain_host import MODULE_NAMES, UltraNativeBrainHost
from .ultra_private_parent import UltraPrivateParentSource


_KEY = object()
_FIELD = "_ultra_connected_source_transaction"
_MEDIA_STACKS, _MEDIA_STACK_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_MEDIA_STACK_FAILURES = weakref.WeakKeyDictionary()
_MEDIA_STACK_RETURNED = weakref.WeakSet()


class _MediaMutationExitStack(ExitStack):
    """Media-only original-stack RETURN witness, never mutation authority."""
    def __init__(self, source, record):
        from .ultra_inherited_imagination_observation import inherited_media_writer_scope
        scope = inherited_media_writer_scope(record, source)
        caller = sys._getframe(1)
        try:
            if (type(source) is not UltraConnectedSourceSnapshot or source._key is not _KEY
                    or caller is not scope.gen.gi_frame
                    or caller.f_code is not UltraConnectedSourceSnapshot.mutation.__wrapped__.__code__):
                raise ValueError("media writer stack has no actual original Source frame")
        finally: del caller
        previous = _MEDIA_STACKS.get(record)
        if previous is not None and previous not in _MEDIA_STACK_RETURNED:
            raise RuntimeError("original media writer still owns an unacknowledged stack")
        super().__init__()
        _MEDIA_STACK_ORIGINS[self] = weakref.ref(source), weakref.ref(record), weakref.ref(scope)
        _MEDIA_STACKS[record] = self  # BEFORE the first actual domain entry/callback.

    def __exit__(self, kind, error, traceback):
        origin = _MEDIA_STACK_ORIGINS.get(self)
        source, record, scope = (None, None, None) if origin is None else tuple(ref() for ref in origin)
        caller = sys._getframe(1)
        try:
            if (source is None or record is None or scope is None or _MEDIA_STACKS.get(record) is not self
                    or caller is not scope.gen.gi_frame or caller.f_locals.get("execution") is not self
                    or caller.f_code is not UltraConnectedSourceSnapshot.mutation.__wrapped__.__code__):
                raise RuntimeError("media writer cannot close another actual Source stack")
        finally: del caller
        try:
            result = super().__exit__(kind, error, traceback)
        except BaseException as failure:
            _MEDIA_STACK_FAILURES[self] = failure
            raise
        _MEDIA_STACK_RETURNED.add(self)  # Only AFTER the real ExitStack RETURN.
        return result


def media_mutation_exit_receipt(source, record, scope):
    """Cleanup-only ACK of this exact original writer; None is NOT an ACK."""
    stack = _MEDIA_STACKS.get(record)
    origin = None if stack is None else _MEDIA_STACK_ORIGINS.get(stack)
    if origin is None or origin[0]() is not source or origin[1]() is not record or origin[2]() is not scope:
        return None
    if stack in _MEDIA_STACK_RETURNED: return stack
    failure = _MEDIA_STACK_FAILURES.get(stack)
    if failure is not None:
        raise RuntimeError("original media writer retains failed domain/stack cleanup") from failure
    return None


def actual_live_hosts(brain):
    """Postorder exact private child shells, followed by the global owner."""
    policy, result, seen = brain.resource_policy, [], set()
    def visit(current):
        if id(current) in seen:
            raise ValueError("native source transaction has duplicated private-shell custody")
        seen.add(id(current))
        host = current.__dict__.get("_ultra_native_host")
        if (type(host) not in (UltraNativeBrainHost, UltraConnectedBrainHost) or host._closed
                or host.resources.policy is not policy or current.resource_policy is not policy
                or current.memory is not host.result.module.memory
                or any(getattr(current, name, None) is not getattr(host.result.module, name) for name in MODULE_NAMES)):
            raise ValueError("native source transaction lost its actual same-RCC module aliases")
        if type(host) is UltraConnectedBrainHost:
            if len(host._parent_shells) != len(host.parent_hosts):
                raise ValueError("native source transaction omitted a preserved private parent service lifetime")
            for source, child in zip(host._parent_shells, host.parent_hosts):
                if (type(source) is not UltraPrivateParentSource or not source._transferred
                        or source._adopted_by is not host or source.host is not child
                        or source.policy is not policy):
                    raise ValueError("native source transaction cannot borrow an original/live external brain")
                visit(source.brain)
        result.append((current, host.bridge_host if type(host) is UltraConnectedBrainHost else host))
    visit(brain)
    return tuple(result)


class UltraConnectedSourceParticipant:
    """Explicit local capability, never an ambient callback permission."""
    def __init__(self, key, owner, brain):
        if key is not _KEY:
            raise ValueError("native source participation requires its actual admitted owner")
        self._key, self.owner, self.brain = key, owner, brain

    def require(self, brain):
        owner = self.owner
        owner._require()
        if (self._key is not _KEY or brain is not self.brain
                or owner.state != "mutating" or brain.__dict__.get(_FIELD) is not owner
                or not all(domain._execution_gate.owns("slow") for domain in owner.domains)):
            raise RuntimeError("native source mutation has no exact held local participation capability")
        return owner

    def save_observed(self, brain, before, source_id):
        owner = self.require(brain)
        if type(before) is not str or not before or type(source_id) is not str or not source_id:
            raise ValueError("native source publication needs its exact observed boundary")
        # The real enclosing CompleteGroup publishes this brain once. This
        # receipt does not assert durable delivery or replace brain.save.
        after = brain.parameter_checksum()
        for checkpoint in brain.ingestion_checkpoints.values():
            if checkpoint.get("neuralStateChecksum") != before:
                raise RuntimeError("native observed act began outside its exact source data cursor")
            checkpoint["neuralStateChecksum"] = after
        owner._observed.append((brain, source_id, before, after))


class UltraConnectedSourceSnapshot:
    """Actual all-source beforeimage retained until accept or exact recovery."""
    def __init__(self, key, brain):
        if key is not _KEY:
            raise ValueError("native source snapshot must be issued by capture")
        host = brain.__dict__.get("_ultra_native_host")
        if type(host) is not UltraConnectedBrainHost or host._closed:
            raise ValueError("native connected source needs its actual owned composite host")
        if str(brain.device)!="cpu":
            from .ultra_app_activity import _adapter
            if _adapter(brain)is None:raise ValueError("connected device source requires its actual prepared native coordinator")
        self._key, self.thread, self.brain, self.host = key, threading.get_ident(), brain, host
        self.pairs = actual_live_hosts(brain)
        self.domains = tuple(host.result.domain.domains)
        self.snapshot, self.journal, self.directory = None, None, None
        self.memories, self.live_hosts = None, None
        self.state, self.closed, self._observed = "capture", False, []
        self._participants = {id(current): UltraConnectedSourceParticipant(_KEY, self, current) for current, _host in self.pairs}
        if any(current.__dict__.get(_FIELD) is not None for current, _host in self.pairs):
            raise RuntimeError("native connected source transactions must not overlap")
        for current, _host in self.pairs: current.__dict__[_FIELD] = self
        from .ultra_complete_abort import prepare_complete_root_beforeimage
        prepare_complete_root_beforeimage(self)

    def _require(self):
        if self._key is not _KEY or self.closed or self.thread != threading.get_ident():
            raise RuntimeError("native source owner is closed, foreign or on another thread")
        if any(current.__dict__.get(_FIELD) is not self for current, _host in self.pairs):
            raise RuntimeError("native source owner lost its actual private-shell markers")

    @classmethod
    def capture(cls, brain):
        from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
        from .ultra_live_host_snapshot import UltraLiveHostSnapshot
        from .ultra_slow_state_snapshot import UltraSlowStateSnapshot
        from .slow_state_snapshot import _LIFETIME
        from .parameter_diagnostics import ParameterDeltaJournal
        result = cls(_KEY, brain)
        try:
            with result.activity_scope(brain),result._freeze_device_sources(),ExitStack() as execution:
                for domain in result.domains: execution.enter_context(domain.slow_transaction())
                # Select fresh paths without a quota callback or filesystem
                # write. The typed live host/clock/SQL fence must own the FIRST
                # admission, before any source may be externally reentered.
                result.directory = Path(brain._live_paging_cache_directory) / ("connected-source-" + uuid.uuid4().hex)
                hooks = result.host.resources.hooks()
                memories = UltraMemoryMutationGroup(result.host.result.memories, result.directory.with_name(result.directory.name + "-memory"),
                    reserve_spill=result.host.resources.reserve_spill)
                result.memories = memories
                live = UltraLiveHostSnapshot(result.pairs, domains=result.domains, resources=hooks,
                    directory=result.directory.with_name(result.directory.name + "-host"))
                result.live_hosts = live
                modules = {name: getattr(brain, name) for name in MODULE_NAMES}
                result.snapshot = UltraSlowStateSnapshot.capture(brain, modules=modules, resources=hooks,
                    directory=result.directory / "neural", disk_reserve=result.host.resources.reserve_spill,
                    allow_growth=True, prepay_restore=True, _fast_memories=memories, _fast_hosts=live)
                # This explicit source owner, not an ambient method finalizer,
                # retains the only prepaid recovery candidate across yields.
                ambient = _LIFETIME.get()
                if ambient is not None: ambient[:] = [value for value in ambient if value is not result.snapshot]
                with memories.fence("native-source-diagnostic-admission"):
                    live._install_settlement_guards()
                    try:
                        result.journal = ParameterDeltaJournal(tuple(modules.items()),
                            directory=result.directory.with_name(result.directory.name + "-delta"),
                            reserve_ram=brain._reserve_core_diagnostic_state, reserve_disk=brain.resource_policy.require_disk,
                            include_state=True, resource_policy=brain.resource_policy)
                        live._validate_original()
                    finally: live._remove_settlement_guards()
            result.state = "retained"
            from .ultra_complete_abort import finish_complete_root_beforeimage
            with result.protocol_admission(): finish_complete_root_beforeimage(result)
            return result
        except BaseException as operation:
            try:
                retained = getattr(operation, "retirement_owner", None)
                if result.snapshot is None and type(retained) is UltraSlowStateSnapshot:
                    result.snapshot = retained
                if result.snapshot is not None and result.snapshot._prepaid is not None:
                    # The complete beforeimage exists. If a late admission
                    # callback changed raw source data, rewind it rather than
                    # accepting that mutation as part of source capture.
                    from .ultra_complete_abort import require_complete_source_rollback
                    require_complete_source_rollback(result)
                    result.state = "recovering"
                    result.snapshot.restore(brain)
                    result.state = "restored"
                if result.memories is not None and not result.memories.closed and result.memories._active and not (
                        result.memories.accepted or result.memories.restored):
                    # No body has been entered. Retire this beforeimage, not
                    # a fabricated successful experience/source receipt.
                    with result.memories.fence("refused-native-source-capture") as capability:
                        result.memories.mark_accepted(capability)
                        if result.live_hosts is not None and not result.live_hosts.closed and result.live_hosts._active and not result.live_hosts.accepted:
                            result.live_hosts.accept()
                elif result.live_hosts is not None and not result.live_hosts.closed and result.live_hosts._active and not result.live_hosts.accepted:
                    result.live_hosts.accept()
                result._close_settled()
            except BaseException as cleanup:
                cleanup.retirement_owner = result
                raise cleanup from operation
            raise

    def participant(self, brain):
        self._require()
        value = self._participants.get(id(brain))
        if value is None or value.brain is not brain:
            raise ValueError("native source participant is not an actual preserved private shell")
        return value

    @contextmanager
    def activity_scope(self, brain):
        """The actual participant's existing device scope, not a new lease/fate."""
        self.participant(brain)
        from .ultra_app_activity import native_activity_scope
        with native_activity_scope(brain): yield

    @contextmanager
    def _freeze_device_sources(self):
        """ALL original GPU sources freeze before the FIRST capture callback."""
        from . import ultra_native_neural_state as neural
        from .ultra_host_activity_state import iter_host_tensor_leaves
        from .ultra_working_continuation import accepted_working_tensor_leaves
        from .ultra_device_tensor_state import freeze_device_tensors
        self._require()
        roots,_=neural._roots(tuple(getattr(self.brain,name)for name in MODULE_NAMES))
        def leaves():
            # The existing neural reader itself caps its inventory at4096;
            # host/accepted records below remain generators, never one
            # unbounded all-host list or tuple before the first admission.
            yield from neural.neural_tensor_leaves(roots)
            for current,host in self.pairs:
                yield from iter_host_tensor_leaves(current,host)
                owner=current.__dict__.get("_ultra_working_continuation")
                if owner is not None:yield from accepted_working_tensor_leaves(owner)
        with ExitStack()as held:
            batch=[]
            for _path,value in leaves():
                if value.device.type=="cpu":continue
                batch.append(value)
                if len(batch)==4096:
                    held.enter_context(freeze_device_tensors(self.host.resources.hooks(),tuple(batch)));batch.clear()
            if batch:held.enter_context(freeze_device_tensors(self.host.resources.hooks(),tuple(batch)))
            yield

    @contextmanager
    def protocol_admission(self):
        """Freeze real public source mutations before a protocol quota call.

        A retained beforeimage alone does not stop a same-thread resource
        callback from configuring a packed owner. The native family phases,
        memory fence and host/SQL guards must already exist at that callback.
        No compute lease is retained when this lexical admission returns.
        """
        from . import ultra_native_neural_state as neural
        self._require()
        if self.state != "retained":
            raise RuntimeError("native protocol admission requires its retained source beforeimage")
        roots, _ = neural._roots(tuple(getattr(self.brain, name) for name in MODULE_NAMES))
        closure = neural._inspect(roots)
        with ExitStack() as held:
            for domain in self.domains: held.enter_context(domain.execution_read(kind="inherited-protocol-admission"))
            held.enter_context(neural._locked(closure))
            held.enter_context(self.memories.fence("inherited-protocol-admission"))
            held.enter_context(neural._fenced(closure))
            before = neural._signature(closure)
            if any(owner.connection.in_transaction for record in self.live_hosts.records
                    for kind, owner in record.sql if kind == "conversation"):
                raise RuntimeError("native protocol admission must not discard an unfinished conversation transaction")
            try:
                self.live_hosts._install_settlement_guards()
                yield
                if neural._signature(closure) != before:
                    raise RuntimeError("native source changed during its fenced protocol resource admission")
            finally: self.live_hosts._remove_settlement_guards()

    @contextmanager
    def mutation(self, *, _media_writer=None):
        if _media_writer is not None:
            with _MediaMutationExitStack(self, _media_writer) as execution:
                self._require()
                if self.state != "retained":
                    raise RuntimeError("native source cannot recursively mutate or mutate after publication/recovery")
                for domain in self.domains: execution.enter_context(domain.slow_transaction())
                self.state = "mutating"
                try: yield self
                finally:
                    if self.state == "mutating": self.state = "retained"
            return
        self._require()
        if self.state != "retained":
            raise RuntimeError("native source cannot recursively mutate or mutate after publication/recovery")
        with ExitStack() as execution:
            for domain in self.domains: execution.enter_context(domain.slow_transaction())
            self.state = "mutating"
            try: yield self
            finally:
                if self.state == "mutating": self.state = "retained"

    def prepare_publication(self):
        self._require()
        if self.state not in ("retained", "publishing"):
            raise RuntimeError("native source publication must follow its completed lexical mutations")
        if any(domain.execution_status()["exclusiveKind"] is not None for domain in self.domains):
            raise RuntimeError("native source cannot publish with a live compute/learning lease")
        self.state = "publishing"

    def accept(self):
        self._require()
        if self.state not in ("retained", "publishing", "accepted"):
            raise RuntimeError("native source cannot accept a failed or active mutation")
        if self.state != "accepted":
            # Fate precedes cleanup callbacks; a lost cleanup ACK must never
            # roll back an already accepted logical/durable source operation.
            self.state = "accepted"
            self.snapshot.accept_source()
        self._close_settled()

    def restore(self):
        self._require()
        if self.state in ("accepted", "mutating", "restored"):
            raise RuntimeError("native source cannot rewind an accepted/active/already restored operation")
        from .ultra_complete_abort import require_complete_source_rollback
        require_complete_source_rollback(self)
        self.state = "recovering"
        try:
            self.snapshot.restore(self.brain)
        except BaseException as error:
            if self.snapshot.recovery_restored: self.state = "restored"
            error.retirement_owner = self
            raise
        self.state = "restored"
        self._close_settled()

    def resume_recovery(self):
        self._require()
        if self.state != "recovering":
            raise RuntimeError("native source has no retained recovery phase")
        from .ultra_complete_abort import require_complete_source_rollback
        require_complete_source_rollback(self)
        try: self.snapshot.resume_recovery()
        except BaseException as error:
            if self.snapshot.recovery_restored: self.state = "restored"
            error.retirement_owner = self
            raise
        self.state = "restored"
        self._close_settled()

    def _close_settled(self):
        if self.journal is not None: self.journal.close(); self.journal = None
        if self.snapshot is not None:
            self.snapshot.retry_cleanup(); self.snapshot.close(); self.snapshot = None
        if self.live_hosts is not None:
            self.live_hosts.close(); self.live_hosts = None
        if self.memories is not None:
            self.memories.close(); self.memories = None
        from .ultra_complete_abort import retire_complete_root_beforeimage
        retire_complete_root_beforeimage(self)
        for current, _host in self.pairs:
            if current.__dict__.get(_FIELD) is self: current.__dict__.pop(_FIELD)
        self.closed = True
        # A retained exception may keep this expired cleanup receipt alive.
        # Once every admission is acknowledged it must not pin the forest.
        self._participants.clear()
        self.pairs, self.domains, self._observed = (), (), []
        self.brain = self.host = None

    def retry_cleanup(self):
        self._require()
        if self.state not in ("accepted", "restored", "capture"):
            raise RuntimeError("native source still owns unaccepted state; restore or accept it explicitly")
        self._close_settled()

    def close(self):
        if self.closed: return
        self._require()
        if self.state in ("accepted", "restored", "capture"): self._close_settled()
        elif self.state == "recovering": self.resume_recovery()
        else: self.restore()


class UltraConnectedExperienceTransaction:
    """Lexical fast experience path; success is in-memory, not delivery proof."""
    def __init__(self, brain):
        self.brain, self.source, self._scope = brain, None, None

    def __enter__(self):
        self.source = UltraConnectedSourceSnapshot.capture(self.brain)
        self._scope = self.source.mutation()
        try: self._scope.__enter__()
        except BaseException:
            self._scope = None
            self.source.close()
            raise
        return self

    @property
    def journal(self): return self.source.journal

    def participant(self): return self.source.participant(self.brain)

    def prepare_publication(self):
        if self._scope is not None:
            self._scope.__exit__(None, None, None); self._scope = None
        self.source.prepare_publication()

    def __exit__(self, kind, value, traceback):
        if self._scope is not None:
            self._scope.__exit__(kind, value, traceback); self._scope = None
        if kind is None: self.source.accept()
        else:
            try: self.source.restore()
            except BaseException as recovery: raise recovery from value
        return False

    def close(self):
        if self._scope is not None:
            self._scope.__exit__(None, None, None); self._scope = None
        if self.source is not None: self.source.close()


__all__ = ["actual_live_hosts", "UltraConnectedSourceSnapshot", "UltraConnectedSourceParticipant",
    "UltraConnectedExperienceTransaction"]
