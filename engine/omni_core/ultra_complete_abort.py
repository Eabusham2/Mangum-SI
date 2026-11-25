"""Original enclosing Complete abort; FILE/beforeimage cleanup, not a Root.

No record here is serialized or authorizes learning. The original Source
captures its Root name/FD before effects. A retained Group may restore ONLY
that same prepaid beforeimage while the global Root is still that OLD name.
Selected child files remain selected historical component facts.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
import weakref

_KEY = object()
_ROOTS, _ORIGINS, _GROUPS, _DATA = (weakref.WeakKeyDictionary() for _ in range(4))
_RECEIPTS = weakref.WeakSet()
_ROOT_CLOSED = weakref.WeakSet()
_ROOT_SELECTED = weakref.WeakSet()
_ROOT_RETIRING = weakref.WeakSet()
_ROOT_GRANTS = weakref.WeakKeyDictionary()
_GROUP_ORIGINS = weakref.WeakKeyDictionary()
_LATCHES = weakref.WeakKeyDictionary()
_EXITED = weakref.WeakSet()
_OUTERS = weakref.WeakKeyDictionary()
_CHUNK = 65536


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _RootBeforeimage:
    def __init__(self, source):
        self.source, self.root = weakref.ref(source), weakref.ref(source.brain)
        self.policy, self.engine, self.thread = source.brain.resource_policy, Path(source.brain.engine_path).absolute(), source.thread
        self.directory = self.file = self.admission = None
        self.nt_directory = None
        self.group, self.closed, self.busy = None, False, False
        self.directory_error = None
        self.nt_error = None

    def open(self):
        from .ultra_state_store import _Directory
        self.directory = _Directory.root(self.engine)
        info = self.directory.stat()
        directory_identity = info.st_dev, info.st_ino
        if os.name == "nt":
            from .root_metadata_publication import _nt_open, _nt_directory_identity
            self.nt_directory = _nt_open(self.engine, directory=True)
            directory_identity = _nt_directory_identity(*self.nt_directory)
        try:
            if os.name == "nt":
                import msvcrt
                from .root_metadata_publication import _nt_open, _nt_close
                api, handle = _nt_open(self.engine / "brain.json", directory=False)
                try: descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
                except BaseException:
                    _nt_close(api, handle)
                    raise
            else: descriptor = self.directory.open("brain.json")
            self.file = os.fdopen(descriptor, "rb", buffering=0)
        except FileNotFoundError: pass
        selected = None if self.file is None else _identity(os.fstat(self.file.fileno()))
        _ORIGINS[self] = (self.source, self.root, self.policy, self.engine, self.thread,
            self.directory, directory_identity, self.file, selected, None, self.nt_directory)
        self.current(deep=False)

    def current(self, *, deep=True):
        from .ultra_state_store import _regular, _safe_ancestors
        origin = _ORIGINS.get(self)
        if (origin is None or self.closed or self.thread != threading.get_ident()
                or (self.source, self.root, self.policy, self.engine, self.thread, self.directory) != origin[:6]
                or self.file is not origin[7] or self.nt_directory is not origin[10]
                or self.admission is not _ROOT_GRANTS.get(self)):
            raise RuntimeError("original Root beforeimage lost its SAME held FILE/thread custody")
        _safe_ancestors(self.engine)
        if self.nt_directory is not None:
            from .root_metadata_publication import _nt_open, _nt_close, _nt_directory_identity
            if _nt_directory_identity(*self.nt_directory) != origin[6]: raise RuntimeError("original Root directory handle changed")
            check = _nt_open(self.engine, directory=True)
            try:
                if _nt_directory_identity(*check) != origin[6]: raise RuntimeError("original Root directory name changed")
            finally: _nt_close(*check)
        else:
            held, named = self.directory.stat(), self.engine.lstat()
            if (held.st_dev, held.st_ino) != origin[6] or (named.st_dev, named.st_ino) != origin[6]:
                raise RuntimeError("original Root directory is no longer CURRENT")
        try: selected = self.directory.stat("brain.json")
        except FileNotFoundError: selected = None
        if deep and origin[9] is None: raise RuntimeError("original Root raw/absence witness has not completed admitted capture")
        if origin[8] is None:
            if selected is not None: raise RuntimeError("original absent Root name was published; enclosing abort refused")
            return
        if selected is None: raise RuntimeError("original Root name disappeared; enclosing abort fate is unknown")
        _regular(selected)
        if self.file.closed or _identity(selected) != origin[8] or _identity(os.fstat(self.file.fileno())) != origin[8]:
            raise RuntimeError("original Root name/FD changed; enclosing abort refused")
        if deep:
            if origin[9] is None: raise RuntimeError("original Root raw witness has not completed admitted capture")
            self.file.seek(0); digest, count = hashlib.sha256(), 0
            while True:
                raw = self.file.read(_CHUNK)
                if not raw: break
                count += len(raw); digest.update(raw)
            self.file.seek(0)
            if count != origin[8][2] or digest.digest() != origin[9]:
                raise RuntimeError("original Root raw selector changed; enclosing abort refused")
            self.current(deep=False)

    def finish(self, source):
        from .basic_substrate import _Admission
        if self.source() is not source or source.state != "retained": raise ValueError("Root FILE capture has another original beforeimage")
        if self.busy: raise RuntimeError("original Root FILE capture cannot recursively stack admission")
        self.busy = True
        try:
            self.current(deep=False)
            if _ORIGINS[self][9] is not None:
                self.current(); return
            if self.admission is None:
                self.admission = _Admission(self.policy)
                _ROOT_GRANTS[self] = self.admission  # Exact original grant custody BEFORE quota.
            self.admission.reserve(4 * _CHUNK, "Ultra original enclosing Root bounded FILE witness")
            self.current(deep=False)
            origin = _ORIGINS[self]
            digest = hashlib.sha256()
            if self.file is not None:
                self.file.seek(0)
                while True:
                    raw = self.file.read(_CHUNK)
                    if not raw: break
                    digest.update(raw)
                self.file.seek(0)
            _ORIGINS[self] = origin[:9] + (digest.digest(), origin[10])
            self.current()
        finally: self.busy = False

    def close(self, *, unchanged=False):
        if self.closed: return
        if self.busy: raise RuntimeError("original Root FILE retirement cannot recursively reenter")
        self.busy = True
        try:
            closed_file_tail = self in _ROOT_RETIRING and self.file is not None and self.file.closed
            if unchanged and not closed_file_tail: self.current()
            origin = _ORIGINS.get(self)
            if origin is not None and (self.directory is not origin[5] or self.file is not origin[7] or self.thread != origin[4]):
                raise RuntimeError("original Root FILE close tail changed its actual captured handles")
            _ROOT_RETIRING.add(self)
            if self.admission is not _ROOT_GRANTS.get(self): raise RuntimeError("Root FILE retirement lost its original metadata admission")
            if self.admission is not None:
                self.admission.close()
                if unchanged: self.current(deep=False)
                self.admission = None
                _ROOT_GRANTS.pop(self, None)
            if self.file is not None: self.file.close()  # SAME IO object: actual closed state survives RETURN loss.
            if self.directory is not None:
                if self.directory_error is not None and self.directory.fd is not None:
                    raise RuntimeError("original Root directory close has an unacknowledged descriptor fate") from self.directory_error
                try: self.directory.close()
                except BaseException as error:
                    self.directory_error = error
                    raise
            if self.nt_directory is not None:
                from .root_metadata_publication import _nt_close
                if self.nt_error is not None: raise RuntimeError("original NT Root handle close remains unknown") from self.nt_error
                try: _nt_close(*self.nt_directory)
                except BaseException as error:
                    self.nt_error = error
                    raise
                self.nt_directory = None
            self.closed = True
            _ROOT_CLOSED.add(self)
            source = self.source()
            if source is not None and _ROOTS.get(source) is self: _ROOTS.pop(source)
            _ORIGINS.pop(self, None)
            self.directory = self.file = self.policy = self.admission = self.group = None
        finally: self.busy = False


def prepare_complete_root_beforeimage(source):
    from .ultra_connected_transaction import UltraConnectedSourceSnapshot
    if type(source) is not UltraConnectedSourceSnapshot: raise TypeError("Root witness needs its actual connected Source")
    source._require()
    if source.state != "capture" or source.snapshot is not None or source in _ROOTS:
        raise RuntimeError("original Root FILE witness must precede Source effects/admission")
    value = _RootBeforeimage(source)
    _ROOTS[source] = value  # BEFORE open/first possible failure; Source owns exact cleanup.
    try: value.open()
    except BaseException as operation:
        # The Source constructor has installed its SAME markers but has not
        # admitted/captured or mutated neural/host state yet. Retire its own
        # new FD custody here, including callers whose capture precedes try.
        # A failed close still exposes that exact original owner; never turn
        # unknown descriptor cleanup into a successful constructor refusal.
        try: UltraConnectedSourceSnapshot.close(source)
        except BaseException as cleanup:
            cleanup.retirement_owner, cleanup.operation_error = source, operation
            raise cleanup from operation
        operation.retirement_owner = source  # Closed historical cleanup DATA only.
        raise


def finish_complete_root_beforeimage(source):
    source._require()
    value = _ROOTS.get(source)
    if value is None: raise RuntimeError("Source lost its pre-effect original Root FILE witness")
    value.finish(source)


def require_complete_source_rollback(source):
    value = _ROOTS.get(source)
    if value is None: raise RuntimeError("Source rollback has no original held Root FILE witness")
    if value in _ROOT_SELECTED: raise RuntimeError("a genuinely selected global Root cannot be rewound as an enclosing abort")
    group = None if value.group is None else value.group()
    actor = None if group is None else _GROUPS.get(group)
    if actor is not None:
        _require_actor(actor)
        if not _LATCHES[actor]["aborting"]:
            raise RuntimeError("original Complete Group must settle its actual Root/child fates before Source rollback")
    root_state = None if actor is None else group._publications.get(actor.root)
    if root_state is not None and root_state.observation is not None:
        if root_state.observation.resolve_fate() not in ("old", "not-attempted"):
            raise RuntimeError("global Root publication is selected or unknown; original beforeimage must remain held")
    value.current(deep=_ORIGINS[value][9] is not None)


def retire_complete_root_beforeimage(source):
    value = _ROOTS.get(source)
    if value is None: return
    group = None if value.group is None else value.group()
    actor = None if group is None else _GROUPS.get(group)
    if actor is not None and _LATCHES[actor]["aborting"]:
        return  # Actual Group now owns this small FD/quota tail until abort ACK.
    value.close()


class CompleteEnclosingAbortDisposition:
    """Fixed historical abort cleanup DATA; never a selected-global receipt."""
    def __init__(self, key):
        if key is not _KEY: raise TypeError("enclosing abort has no caller/JSON issuer")
        _RECEIPTS.add(self)
    @property
    def outcome(self): return "aborted"


class CompleteEnclosingAbortAcknowledged(RuntimeError):
    """The failed operation was restored, not successfully globally committed."""
    def __init__(self, receipt):
        if type(receipt) is not CompleteEnclosingAbortDisposition or type(_DATA.get(receipt)) is not tuple:
            raise ValueError("enclosing abort presentation has no actual terminal cleanup receipt")
        self.receipt = receipt
        self.data = {"completeEnclosingAbort": True, "recoverable": True, "sourceRollbackAcknowledged": True,
            "globalRootSelected": False, "childSelectionsPreserved": True, "neuralWorkRepeated": False}
        super().__init__("original global Root was not selected; its SAME enclosing beforeimage and cleanup were acknowledged")


class _EnclosingAbort:
    def __init__(self, group, source, guard):
        self.group, self.source, self.guard = group, source, guard
        self.root, self.thread = group._root_owner, group.thread
        self.receipt = CompleteEnclosingAbortDisposition(_KEY)
        _LATCHES[self] = {"aborting": False, "busy": False, "restored": False, "serialized": False,
            "states": None, "terminal": None, "rootFate": None}


def bind_complete_group_beforeimage(group):
    from .ultra_connected_transaction import UltraConnectedSourceSnapshot
    source = group._root_owner.brain.__dict__.get("_ultra_connected_source_transaction")
    if source is None: return  # No beforeimage means no automatic enclosing abort capability.
    if type(source) is not UltraConnectedSourceSnapshot: raise TypeError("Complete group found a foreign Source beforeimage")
    source._require()
    guard = _ROOTS.get(source)
    if (source.brain is not group._root_owner.brain or source.state != "publishing" or guard is None
            or source.host.resources.policy is not group.policy
            or {id(owner.brain) for owner in group.owners} != {id(brain) for brain, _host in source.pairs}):
        raise ValueError("Complete group must retain its SAME original all-owner publication beforeimage")
    if group in _GROUPS or guard.group is not None:
        raise RuntimeError("Source still belongs to its original Complete group; no actor replacement is allowed")
    guard.current()
    actor = _EnclosingAbort(group, source, guard)
    _GROUPS[group] = actor
    _GROUP_ORIGINS[actor] = (weakref.ref(group), weakref.ref(source), weakref.ref(group._root_owner), guard, group.thread, actor.receipt)
    guard.group = weakref.ref(group)


def note_complete_group_exit(group):
    actor = _GROUPS.get(group)
    if actor is not None:
        import inspect
        from .ultra_complete_group import UltraCompleteStateGroup
        frame = inspect.currentframe()
        try:
            caller = None if frame is None else frame.f_back
            if caller is None or caller.f_code is not UltraCompleteStateGroup.__exit__.__code__ or caller.f_locals.get("self") is not group:
                raise ValueError("enclosing abort needs its actual original Group exit boundary")
        finally: del frame
        _EXITED.add(group)


def _require_actor(actor):
    original = _GROUP_ORIGINS.get(actor)
    if (type(actor) is not _EnclosingAbort or original is None or original[0]() is not actor.group
            or original[1]() is not actor.source or original[2]() is not actor.root or original[3] is not actor.guard
            or original[4] != actor.thread or threading.get_ident() != actor.thread or _GROUPS.get(actor.group) is not actor
            or original[5] is not actor.receipt or actor not in _LATCHES):
        raise ValueError("enclosing abort lost its original private Group/Root/Source association")
    return actor


def release_complete_group_beforeimage(group):
    actor = _GROUPS.get(group)
    if actor is None: return
    _require_actor(actor)
    phase = _LATCHES[actor]
    if phase["aborting"]:
        if not phase["restored"] or actor.guard not in _ROOT_CLOSED:
            raise RuntimeError("original enclosing abort still owns its Source/FILE cleanup")
        return  # Resolver retains the exact actor through terminal DATA issuance.
    root_state = group._publications.get(actor.root)
    if root_state is not None and root_state._outcome == "selected": _ROOT_SELECTED.add(actor.guard)
    actor.guard.group = None
    _GROUPS.pop(group, None)
    _GROUP_ORIGINS.pop(actor, None)
    _LATCHES.pop(actor, None)
    _OUTERS.pop(group, None)


def bind_complete_enclosing_scopes(group, lifetime):
    """One closed actual outer data-publication receiver, never a callback plugin."""
    from .ultra_connected_execution import _RootPublicationLifetime, _COMPLETE_LIFETIMES
    if (type(lifetime) is not _RootPublicationLifetime or lifetime not in _COMPLETE_LIFETIMES
            or lifetime.group is not group or lifetime.owner is not group._root_owner or group in _OUTERS):
        raise ValueError("enclosing scopes must be the SAME original native Root publication lifetime")
    lifetime.require()
    _OUTERS[group] = (weakref.ref(lifetime), _RootPublicationLifetime.close_stack,
        weakref.ref(lifetime.snapshot), weakref.ref(lifetime.owner), lifetime.thread)


def _close_enclosing_scopes(actor):
    receiver = _OUTERS.get(actor.group)
    if receiver is None: return
    lifetime = receiver[0]()
    if (lifetime is None or lifetime.group is not actor.group or lifetime.snapshot is not actor.source
            or receiver[2]() is not actor.source or receiver[3]() is not actor.root or receiver[4] != actor.thread):
        raise ValueError("enclosing abort lost its original actual outer publication scopes")
    lifetime.require()
    bound = lifetime.close_stack
    if getattr(bound, "__self__", None) is not lifetime or getattr(bound, "__func__", None) is not receiver[1]:
        raise ValueError("enclosing abort refuses a rebound original data-scope cleanup receiver")
    receiver[1](lifetime)  # SAME retained ExitStack close only; no Save/learning/frame replay.
    from .ultra_connected_execution import _COMPLETE_STACK_ACKS
    if lifetime not in _COMPLETE_STACK_ACKS: raise RuntimeError("original enclosing data-scope cleanup has no private return ACK")


def pending_complete_enclosing_publication(root_owner, source):
    """Actual child-state routing ONLY when no Root candidate was prepared."""
    guard = _ROOTS.get(source)
    group = None if guard is None or guard.group is None else guard.group()
    actor = None if group is None else _GROUPS.get(group)
    if actor is None: return None
    _require_actor(actor)
    if actor.root is not root_owner or actor.source is not source: raise ValueError("enclosing state lookup changed its original Source")
    pending = group._pending_publication
    if pending is not None:
        if group._publications.get(pending.owner) is not pending: raise ValueError("enclosing lookup found a foreign retained state")
        return pending
    return next((value for value in group._publications.values() if not value.global_root and value._outcome == "selected"), None)


def require_complete_enclosing_abort(receipt, root_owner, source):
    value = _DATA.get(receipt)
    if (type(receipt) is not CompleteEnclosingAbortDisposition or receipt not in _RECEIPTS or type(value) is not tuple
            or value[0]() is not root_owner or value[1]() is not source):
        raise ValueError("enclosing abort lacks its original terminal Group/Source cleanup ACK")
    return receipt


def settle_complete_enclosing_abort(state, root_owner, source):
    """Return abort DATA only for THIS exited Group and original Source.

    None preserves the normal selected-global path. UNKNOWN always raises;
    no new Save, Group, observer callback shape, learner or Root is created.
    """
    from .ultra_complete_commit import UltraCompletePublicationPending, UltraCompletePublicationState, _STATES
    if type(state) is not UltraCompletePublicationState or state not in _STATES:
        raise TypeError("enclosing abort requires its actual original Complete state")
    state.require_owner(state.owner)
    previous = getattr(state, "_enclosing_abort", None)
    if previous is not None: return require_complete_enclosing_abort(previous, root_owner, source)
    group = state.group
    actor = None if group is None else _GROUPS.get(group)
    if actor is None: actor = getattr(state, "_enclosing_abort_pending", None)
    if actor is None: return None
    _require_actor(actor)
    phase = _LATCHES[actor]
    group = actor.group
    if (actor.root is not root_owner or actor.source is not source or actor.thread != threading.get_ident()
            or _GROUPS.get(group) is not actor or group._publications.get(state.owner) is not state):
        raise ValueError("enclosing abort changed its actual Group/Root/Source")
    if group not in _EXITED or phase["busy"]: raise UltraCompletePublicationPending(state, "original enclosing Group frame has not exited or is settling")
    phase["busy"] = True
    try:
        if phase["restored"] and actor.guard in _ROOT_CLOSED:
            return _finish_enclosing_abort(actor)  # Fixed cleanup DATA only.
        if phase["restored"] and actor.guard in _ROOT_RETIRING:
            # A lost close RETURN after the actual IO object closed is a
            # cleanup-only tail, not permission to rehash/re-admit or rewind.
            actor.guard.close(unchanged=True)
            if actor.guard not in _ROOT_CLOSED: raise RuntimeError("original Root FILE retirement has no actual terminal ACK")
            return _finish_enclosing_abort(actor)
        route = _resolve_enclosing_fates(actor)
        if route is None: return None
        root_fate, selected = route
        phase["aborting"] = True
        return _restore_enclosing_abort(actor, state, root_fate, selected)
    finally: phase["busy"] = False


def _resolve_enclosing_fates(actor):
    group, root_owner, phase = actor.group, actor.root, _LATCHES[actor]
    root_state = group._publications.get(root_owner)
    if root_state is not None and root_state.observation is not None:
        disposition = root_state.resolve(root_owner)
        if disposition.outcome == "selected": return None
        root_fate = "old"
    else: root_fate = "not-attempted"
    actor.guard.current()
    if not phase["serialized"]:
        for value in group._publications.values():
            if not value.global_root and value.observation is not None:
                value.resolve(value.owner)  # UNKNOWN never becomes an OLD abort.
                actor.guard.current()
    selected = [value for value in group._publications.values() if not value.global_root and value._outcome == "selected"]
    return None if not selected else (root_fate, selected)


def _restore_enclosing_abort(actor, state, root_fate, selected):
    from .ultra_complete_commit import UltraCompletePublicationPending
    group, source, root_owner, phase = actor.group, actor.source, actor.root, _LATCHES[actor]
    phase["rootFate"] = root_fate
    try:
        if phase["states"] is None:
            phase["states"] = tuple(group._publications.values())
            for value in phase["states"]: value._enclosing_abort_pending = actor
        if not phase["serialized"]:
            for value in group._publications.values():
                if value.observation is not None: value.resolve(value.owner)
                actor.guard.current()
                if value._outcome == "selected":
                    for observer in value._observers: observer.retry_notification()
                    value.register_component()
                    value.require_current()
                else:
                    if value._outcome == "prepared": value._outcome = "old"
                    if value.observation is not None and value.observation.proof() is not None:
                        value.observation.retire_old()
                value._finish_atomic_directory()
            phase["serialized"] = True
        group._drain_original_group()
        for owner in group.owners: owner._busy = True
        actor.guard.current()
        _close_enclosing_scopes(actor)
        actor.guard.current()
        if not phase["restored"]:
            if not source.closed:
                if source.state == "recovering": source.resume_recovery()
                elif source.state == "restored": source.retry_cleanup()
                else: source.restore()
            if not source.closed or source.state != "restored":
                raise UltraCompletePublicationPending(state, "original enclosing beforeimage has no restore/cleanup ACK")
            phase["restored"] = True
        actor.guard.current()
        actor.guard.close(unchanged=True)
        phase["terminal"] = (weakref.ref(root_owner), weakref.ref(source), phase["rootFate"],
            tuple((str(value.engine), value._parent_seal) for value in selected))
        return _finish_enclosing_abort(actor)
    except BaseException as error:
        error.retirement_owner = actor.group
        raise


def _finish_enclosing_abort(actor):
    # Only fixed historical cleanup DATA. No resource callback or restore is
    # repeated after the actual original Source/FD/quota retirement ACKs.
    phase = _LATCHES[actor]
    if phase["terminal"] is None:
        phase["terminal"] = (weakref.ref(actor.root), weakref.ref(actor.source), phase["rootFate"],
            tuple((str(value.engine), value._parent_seal) for value in phase["states"] if value._outcome == "selected"))
    group, receipt = actor.group, actor.receipt
    group._finish_original_group()
    _DATA[receipt] = phase["terminal"]
    for value in phase["states"]:
        value._enclosing_abort, value._enclosing_abort_pending = receipt, None
    phase["aborting"] = False
    _GROUPS.pop(group, None)
    _GROUP_ORIGINS.pop(actor, None)
    _LATCHES.pop(actor, None)
    _OUTERS.pop(group, None)
    actor.group = actor.source = actor.guard = actor.root = None
    return receipt


def settle_bound_complete_enclosing_abort(group, state):
    actor = _GROUPS.get(group)
    return None if actor is None else settle_complete_enclosing_abort(state, actor.root, actor.source)


__all__ = ["CompleteEnclosingAbortDisposition", "CompleteEnclosingAbortAcknowledged", "prepare_complete_root_beforeimage", "finish_complete_root_beforeimage",
    "require_complete_source_rollback", "retire_complete_root_beforeimage", "bind_complete_group_beforeimage",
    "note_complete_group_exit", "release_complete_group_beforeimage", "settle_complete_enclosing_abort", "require_complete_enclosing_abort",
    "settle_bound_complete_enclosing_abort", "pending_complete_enclosing_publication", "bind_complete_enclosing_scopes"]
