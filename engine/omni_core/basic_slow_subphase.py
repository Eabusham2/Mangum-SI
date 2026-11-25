"""A slow-only savepoint INSIDE the original Basic Root/Step/journal.

S0 remains the original fast+slow Root beforeimage. This actor is issued before
reply slow learning, retains only first-before changed packed groups in the
EXISTING derivative database, and delegates real frontier/growth/host ACKs to
their original owners. It creates no model, Root, optimizer or parallel store.
"""
from __future__ import annotations

from contextvars import ContextVar
import hashlib
import math
import threading
from types import MappingProxyType
import weakref

import torch

from .basic_packed_owner import BasicSourceIntegrityError, BasicOwnerCleanupPending
from .basic_substrate import _Admission
from .basic_ternary_layout import FULL_GROUP_BITS, group_bit_span
from .basic_ternary_codec import _group_rank


_KEY = object()
_ISSUED, _CUSTODY, _SOURCES, _RECEIPTS = weakref.WeakSet(), set(), weakref.WeakSet(), weakref.WeakSet()
_ORIGINS, _PHASES, _FATES, _MARGINS = (weakref.WeakKeyDictionary() for _ in range(4))
_SOURCE_ORIGINS = weakref.WeakKeyDictionary()
_BEFORES, _ADMISSIONS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_CAPTURING, _RESTORING, _ACCEPTING, _CLOSING = (ContextVar(name, default=None) for name in (
    "basic_slow_capture", "basic_slow_restore", "basic_slow_accept", "basic_slow_close"))
_TABLE = "basic_slow_before"


def require_basic_slow_subphase(value, *, step=None, snapshot=None):
    """Private identity only. This does not grant compute/Root OLD authority."""
    original = _ORIGINS.get(value) if type(value) is BasicSlowSubphase else None
    if original is None or value not in _ISSUED or threading.get_ident() != original[5]:
        raise TypeError("Basic slow subphase lacks its original privately issued host/Step")
    if step is not None and original[2]() is not step or snapshot is not None and original[3]() is not snapshot:
        raise TypeError("Basic slow subphase borrowed another actual Step/beforeimage")
    if value.phase != "closed":
        if (value.brain is not original[0]() or value.operation is not original[1]() or value.step is not original[2]()
                or value.snapshot is not original[3]() or value.domain is not original[4]()
                or value.thread != original[5] or value.policy is not value.domain.policy
                or value.controller is not value.step.controller or value.database is not value.controller.database
                or value.snapshot.source_token is not original[6]
                or getattr(value.step, "_slow_subphase", None) is not value):
            raise BasicSourceIntegrityError("Basic slow subphase changed its original Root S0/Step/journal binding")
        if value.fate is None and (value.snapshot._before_head is not original[7]
                or value.snapshot.rng_before is not original[8] or value.snapshot._before_expected_rng is not original[9]):
            raise BasicSourceIntegrityError("Basic slow mutation changed its immutable original Root S0")
        captured = _BEFORES.get(value)
        if captured is not None and value.fate is None and (value.owners is not captured[0] or value.before is not captured[1]):
            raise BasicSourceIntegrityError("Basic slow subphase replaced its private admitted owner/seal capture")
        admission = _ADMISSIONS.get(value)
        if admission is not None and value.admission is not admission:
            raise BasicSourceIntegrityError("Basic slow subphase substituted its actual metadata grant")
    return value


def _lexical(value, snapshot, context, phase):
    require_basic_slow_subphase(value, snapshot=snapshot)
    if context.get() is not value or value.phase != phase:
        raise TypeError("Basic slow participant lacks its actual lexical " + phase + " owner")
    return value


def require_basic_slow_capture(value, snapshot): return _lexical(value, snapshot, _CAPTURING, "preparing")
def require_basic_slow_restore(value, snapshot): return _lexical(value, snapshot, _RESTORING, "rejecting")
def require_basic_slow_accept(value, snapshot): return _lexical(value, snapshot, _ACCEPTING, "accepting")


def require_basic_slow_close(value):
    require_basic_slow_subphase(value)
    if _CLOSING.get() is not value or value.fate not in ("accepted", "rejected", "root-aborted"):
        raise TypeError("Basic slow capture cannot retire before its actual local disposition")
    return value


def basic_slow_subphase_mutation_entry(step):
    actor = getattr(step, "_slow_subphase", None)
    if actor is None: return
    require_basic_slow_subphase(actor, step=step)
    if actor.phase != "active":
        raise BasicOwnerCleanupPending(actor, RuntimeError("Basic slow subphase is not an active mutation source"))


def require_basic_slow_entry(step, action, owner=None):
    actor = getattr(step, "_slow_subphase", None)
    if actor is None: return
    require_basic_slow_subphase(actor, step=step)
    if action in ("save", "close") or actor.phase != "active":
        raise BasicOwnerCleanupPending(actor, RuntimeError("Basic slow disposition/cleanup must precede " + str(action)))
    if owner is not None and step.owners.get(owner.owner_id) is not owner:
        raise TypeError("Basic slow operation has another original canonical owner")


def _closed_report(value, budget=None, depth=0):
    budget = [65536] if budget is None else budget
    if depth > 16: raise ValueError("Basic retention reading exceeds its bounded DATA depth")
    budget[0] -= 64
    if value is None or type(value) in (bool, int): result = value
    elif type(value) is float and math.isfinite(value): result = value
    elif type(value) is str:
        budget[0] -= len(value) * 4; result = value
    elif type(value) is dict:
        if any(type(key) is not str for key in value): raise TypeError("Basic retention reading keys must be DATA")
        result = {key: _closed_report(item, budget, depth + 1) for key, item in value.items()}
    else: raise TypeError("Basic retention reading is not closed numerical DATA")
    if budget[0] < 0: raise ValueError("Basic retention reading exceeds its held metadata window")
    return result


class BasicRetentionMarginShortfall(RuntimeError):
    """A private finite-confidence result, never a resource/cleanup success."""
    def __init__(self, key, actor, report):
        if key is not _KEY or require_basic_slow_subphase(actor).phase != "active":
            raise TypeError("Basic margin shortfall needs its actual original slow actor")
        self.report = _closed_report(report)
        _MARGINS[self] = weakref.ref(actor), actor.snapshot.source_token, actor.thread
        super().__init__("exact-route action retention did not recover its margin")


def retention_margin_shortfall(brain, operation, report):
    actor = getattr(operation.step, "_slow_subphase", None)
    require_basic_slow_subphase(actor, step=operation.step, snapshot=operation.snapshot)
    if actor.brain is not brain or actor.operation is not operation or actor.phase != "active":
        raise TypeError("Basic confidence result cannot select a different actual slow source")
    return BasicRetentionMarginShortfall(_KEY, actor, report)


def is_basic_retention_margin_shortfall(error, actor):
    value = _MARGINS.get(error) if type(error) is BasicRetentionMarginShortfall else None
    return (value is not None and value[0]() is actor and value[1] is actor.snapshot.source_token
        and value[2] == threading.get_ident())


class _Disposition:
    def __init__(self, key, actor, fate):
        if key is not _KEY: raise TypeError("Basic slow disposition has no DATA issuer")
        self.actor, self.fate = weakref.ref(actor), fate
        _RECEIPTS.add(self)


def require_basic_slow_disposition(value, actor, *, rejected=False):
    require_basic_slow_subphase(actor)
    if (type(value) is not _Disposition or value not in _RECEIPTS or value.actor() is not actor
            or value is not actor.receipt or value.fate != actor.fate or actor.phase != "closed"
            or rejected and value.fate != "rejected"):
        raise TypeError("Basic slow result lacks the actual completed local rollback/cleanup ACK")
    return value  # Fixed LOCAL DATA, not Root selection or future compute permission.


class BasicSlowSubphase:
    def __init__(self, key, brain, operation):
        if key is not _KEY: raise TypeError("Basic slow savepoint has no caller/serialized constructor")
        self.brain, self.operation, self.step, self.snapshot = brain, operation, operation.step, operation.snapshot
        self.domain, self.policy, self.thread = operation.domain, operation.domain.policy, threading.get_ident()
        self.controller, self.database = self.step.controller, self.step.controller.database
        self.frontier = self.growth = self.host = self.receipt = None
        self.owners, self.before, self.admission = (), {}, None
        self._capturing_update = self._prefix = None
        _ISSUED.add(self); _CUSTODY.add(self); _PHASES[self] = "preparing"; _FATES[self] = None
        _ORIGINS[self] = (weakref.ref(brain), weakref.ref(operation), weakref.ref(self.step), weakref.ref(self.snapshot),
            weakref.ref(self.domain), self.thread, self.snapshot.source_token, self.snapshot._before_head,
            self.snapshot.rng_before, self.snapshot._before_expected_rng)
        self.step._slow_subphase = self  # Strong actual custody BEFORE the first quota/callback.

    @property
    def phase(self): return _PHASES[self]
    @property
    def fate(self): return _FATES[self]

    def prepare(self):
        from .basic_learning import capture_basic_slow_frontier
        from .basic_brain_growth import capture_basic_brain_growth_slow
        from .basic_host_phase import capture_basic_slow_host
        require_basic_slow_subphase(self)
        if self.phase != "preparing" or self.admission is not None or _CAPTURING.get() is self:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow capture cannot reenter or rebase an earlier admission"))
        self.operation.require()
        self.snapshot.require_original(self.step, verify_bytes=True)
        if self.step.phase != "collecting" or self.operation.trainer or self.step._bindings:
            raise RuntimeError("Basic slow savepoint must precede its first slow derivative/update")
        original_head, count = self.domain._learning_head, len(self.domain._owners)
        self.admission = _Admission(self.policy)
        _ADMISSIONS[self] = self.admission
        token = _CAPTURING.set(self)
        try:
            self.step._admitting = True
            try:
                with self.snapshot._activity_callback():
                    self.admission.reserve(1048576 + count * 8192, "Basic same-Root slow savepoint metadata/group window")
            finally: self.step._admitting = False
            self.operation.require()
            if self.domain._learning_head is not original_head or len(self.domain._owners) != count:
                raise BasicSourceIntegrityError("Basic source changed before its admitted slow savepoint capture")
            self.snapshot.require_original(self.step, verify_bytes=True)
            self.owners = self.snapshot._current_owners()
            self.before = MappingProxyType({owner: owner._canonical_state[1] for _name, owner in self.owners})
            _BEFORES[self] = self.owners, self.before
            self.frontier = capture_basic_slow_frontier(self)
            self.growth = capture_basic_brain_growth_slow(self)
            self.host = capture_basic_slow_host(self)
            self.controller.reserve(ram_bytes=8192, disk_bytes=8192)
            self.database.execute("CREATE TABLE IF NOT EXISTS basic_slow_before(owner TEXT NOT NULL,stream TEXT NOT NULL,"
                "group_index INTEGER NOT NULL,trits INTEGER NOT NULL,packed BLOB NOT NULL,sha256 BLOB NOT NULL,"
                "PRIMARY KEY(owner,stream,group_index)) WITHOUT ROWID")
            self.database.commit()
            if self.database.execute("SELECT COUNT(*) FROM basic_slow_before").fetchone()[0]:
                raise BasicSourceIntegrityError("Basic slow journal still belongs to an earlier unresolved actor")
            self.operation.require()
            _PHASES[self] = "active"
            return self
        finally: _CAPTURING.reset(token)

    def before_digests(self, owner):
        require_basic_slow_subphase(self)
        captured = _BEFORES.get(self)
        if captured is None or owner not in captured[1]: raise TypeError("Basic slow restore has no original current owner")
        return captured[1][owner]

    def capture_update(self, update):
        from .basic_group_update import require_basic_group_update
        require_basic_group_update(update, update._owner)
        require_basic_slow_subphase(self, step=update._basic_parent)
        if self.phase == "rejecting":
            require_basic_slow_proposal(update._learning_source, update._owner)
            return  # A real inverse proposal cannot replace first-before rows.
        if self.phase != "active" or not update._busy or update._basic_parent is not self.step:
            raise RuntimeError("Basic slow capture lacks its actual prepared-union boundary")
        owner = update._owner
        if owner not in self.before:
            from .basic_brain_growth import require_basic_brain_growth_slow_owner
            require_basic_brain_growth_slow_owner(self, owner)
            return  # This genuine slow-growth suffix is retired, not copied.
        self._capturing_update = update
        try:
            for union in update._unions:
                if union.before == union.after: continue
                stream = "weights" if union.name == "_basic_codes" else "bias" if union.name == "_basic_bias_codes" else None
                if stream is None: raise TypeError("Basic slow trial cannot capture mutable scales or foreign state")
                spec = owner.layout.weights if stream == "weights" else owner.layout.bias_stream
                index = max(0, union.start * 8 // FULL_GROUP_BITS)
                while index < spec.groups:
                    span = group_bit_span(spec, index)
                    if span.byte_start >= union.start + len(union.before): break
                    offset = span.byte_start - union.start
                    if offset >= 0 and offset + span.byte_count <= len(union.before):
                        rank_mask = (1 << span.rank_bits) - 1
                        allowed = int.from_bytes(union.mask[offset:offset + span.byte_count], "little") >> span.bit_shift
                        before = union.before[offset:offset + span.byte_count]
                        after = union.after[offset:offset + span.byte_count]
                        if allowed & rank_mask == rank_mask and _group_rank(before, span) != _group_rank(after, span):
                            self.controller.reserve(ram_bytes=8192, disk_bytes=4096)
                            require_basic_slow_subphase(self, step=update._basic_parent)
                            self.database.execute("INSERT OR IGNORE INTO basic_slow_before VALUES(?,?,?,?,?,?)",
                                (owner.owner_id, stream, index, span.trits, before, hashlib.sha256(before).digest()))
                            self.database.commit()
                    index += 1
        finally: self._capturing_update = None

    def restore_sources(self):
        require_basic_slow_restore(self, self.snapshot)
        for _name, owner in self.owners:
            yield BasicSlowRestoreSource(_KEY, self, owner)

    def accept(self):
        from .basic_learning import accept_basic_slow_frontier
        from .basic_brain_growth import accept_basic_brain_growth_slow
        require_basic_slow_subphase(self)
        if self.fate == "accepted": self.close(); return self.receipt
        if _ACCEPTING.get() is self:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow acceptance cannot reenter its own callback"))
        if self.phase not in ("active", "accepting"):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow result is not ready for local acceptance"))
        if self.receipt is None: self.receipt = _Disposition(_KEY, self, "accepted")
        _PHASES[self] = "accepting"; token = _ACCEPTING.set(self)
        try:
            accept_basic_slow_frontier(self)
            accept_basic_brain_growth_slow(self)
            _FATES[self] = "accepted"
        finally: _ACCEPTING.reset(token)
        self.close()
        return self.receipt

    def reject(self, error):
        from .basic_learning import restore_basic_slow_frontier
        from .basic_brain_growth import reject_basic_brain_growth_slow
        from .basic_host_phase import restore_basic_slow_host
        require_basic_slow_subphase(self)
        if self.fate == "rejected": self.close(); return self.receipt
        if _RESTORING.get() is self:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow rejection cannot reenter its original restoration"))
        if not is_basic_retention_margin_shortfall(error, self) or self.phase not in ("active", "rejecting"):
            raise TypeError("Only this actual finite retention shortfall may reject its slow subphase")
        if self.operation.trainer or self.step._bindings:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow rejection still owns actual derivative inputs"))
        if self.snapshot.outer_owner is not None and self.snapshot.outer_owner.reconcile_publication() is not None:
            raise BasicOwnerCleanupPending(self, RuntimeError("The actual Basic Root already selected its state; slow undo is forbidden"))
        if self.receipt is None: self.receipt = _Disposition(_KEY, self, "rejected")
        _PHASES[self] = "rejecting"; token = _RESTORING.set(self)
        try:
            reject_basic_brain_growth_slow(self)
            restore_basic_slow_frontier(self)
            restore_basic_slow_host(self)
            _FATES[self] = "rejected"
        finally: _RESTORING.reset(token)
        self.close()
        return self.receipt

    def close(self):
        from .basic_host_phase import close_basic_slow_host
        from .basic_learning import close_basic_slow_frontier
        from .basic_brain_growth import close_basic_brain_growth_slow
        require_basic_slow_subphase(self)
        if self.phase == "closed": self._finish_closed_metadata(); return
        if _CLOSING.get() is self:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow cleanup cannot reenter its own actual ACK"))
        if self.fate is None: raise BasicOwnerCleanupPending(self, RuntimeError("Basic slow trial still owns its unknown local fate"))
        token = _CLOSING.set(self)
        try:
            if self.host is not None: close_basic_slow_host(self)
            if self.growth is not None: close_basic_brain_growth_slow(self)
            if self.database is not None:
                exists = self.database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (_TABLE,)).fetchone()
                if exists is not None:
                    self.database.execute("DELETE FROM basic_slow_before"); self.database.commit()
            if self.frontier is not None: close_basic_slow_frontier(self)
            self.frontier = self.growth = self.host = None
            self.owners, self.before = (), {}
            _BEFORES.pop(self, None)
            original = _ORIGINS[self]
            _ORIGINS[self] = original[:7] + (None, None, None)
            if self.admission is not None:
                self.admission.close()
                _ADMISSIONS.pop(self, None)
                self.admission = None
            if self.step._slow_subphase is not self: raise BasicSourceIntegrityError("Basic slow cleanup changed its original Step owner")
            _PHASES[self] = "closed"
            self._finish_closed_metadata()
        finally: _CLOSING.reset(token)

    def _finish_closed_metadata(self):
        # A lost cleanup RETURN can leave the actual Step mirror populated
        # after every real grant/child ACK. Fixed closed DATA may detach ONLY
        # that same mirror; no current-source validation or new grant occurs.
        original = _ORIGINS[self]
        step = original[2]()
        if step is not None and getattr(step, "_slow_subphase", None) is self:
            step._slow_subphase = None
        self.brain = self.operation = self.step = self.snapshot = self.domain = self.policy = None
        self.controller = self.database = None
        _CUSTODY.discard(self)


class BasicSlowRestoreSource:
    """An actual saved group, never a caller-supplied ternary replacement."""
    def __init__(self, key, actor, owner):
        if key is not _KEY: raise TypeError("Basic slow inverse proposal has no external issuer")
        require_basic_slow_restore(actor, actor.snapshot)
        if owner not in actor.before: raise TypeError("Basic slow inverse source has another original owner")
        self.actor, self.step, self.owner = actor, actor.step, owner
        self.group_count = actor.database.execute("SELECT COUNT(*) FROM basic_slow_before WHERE owner=?", (owner.owner_id,)).fetchone()[0]
        _SOURCES.add(self)
        _SOURCE_ORIGINS[self] = weakref.ref(actor), weakref.ref(self.step), weakref.ref(owner), self.group_count
    def descriptors(self):
        from .basic_group_update import BasicGroupReplacement
        require_basic_slow_proposal(self, self.owner)
        last = None
        while True:
            row = (self.actor.database.execute("SELECT stream,group_index,trits FROM basic_slow_before WHERE owner=? ORDER BY stream,group_index LIMIT 1", (self.owner.owner_id,)).fetchone()
                if last is None else self.actor.database.execute("SELECT stream,group_index,trits FROM basic_slow_before WHERE owner=? AND (stream,group_index)>(?,?) ORDER BY stream,group_index LIMIT 1", (self.owner.owner_id, *last)).fetchone())
            if row is None: return
            stream, index, trits = row
            spec = self.owner.layout.weights if stream == "weights" else self.owner.layout.bias_stream
            if spec is None or group_bit_span(spec, index).trits != trits: raise BasicSourceIntegrityError("Basic slow inverse journal changed its exact logical group")
            yield BasicGroupReplacement(stream, index, None)
            last = stream, index
    def replacement(self, stream, group, spec, span, covering):
        require_basic_slow_proposal(self, self.owner)
        row = self.actor.database.execute("SELECT trits,packed,sha256 FROM basic_slow_before WHERE owner=? AND stream=? AND group_index=?", (self.owner.owner_id, stream, group)).fetchone()
        if (row is None or row[0] != span.trits or len(row[1]) != span.byte_count or len(row[1]) > 27
                or hashlib.sha256(row[1]).digest() != row[2]):
            raise BasicSourceIntegrityError("Basic slow inverse source lost its immutable first-before group")
        rank, values = _group_rank(row[1], span), []
        for _index in range(span.trits): rank, digit = divmod(rank, 3); values.append(digit - 1)
        return tuple(values)


def require_basic_slow_proposal(value, owner):
    original = _SOURCE_ORIGINS.get(value) if type(value) is BasicSlowRestoreSource else None
    if (original is None or value not in _SOURCES or value.actor is not original[0]() or value.step is not original[1]()
            or value.owner is not original[2]() or value.group_count != original[3] or value.owner is not owner
            or value.step is not value.actor.step or owner not in value.actor.before):
        raise TypeError("Basic inverse proposal lacks its actual original slow/Step source")
    require_basic_slow_restore(value.actor, value.actor.snapshot)
    return value


def begin_basic_slow_subphase(brain):
    from .basic_learning import basic_domain_for_brain, _current_brain_operation
    domain = basic_domain_for_brain(brain)
    if domain is None: return None
    operation = _current_brain_operation(brain, domain)
    if operation is None or operation.sealed or getattr(operation.step, "_slow_subphase", None) is not None:
        raise RuntimeError("Basic reply slow phase requires its original unsealed fast-admission Step")
    actor = BasicSlowSubphase(_KEY, brain, operation)
    try: return actor.prepare()
    except BaseException as error:
        error.retirement_owner = actor
        raise


def prepare_basic_slow_update(update):
    actor = getattr(update._basic_parent, "_slow_subphase", None)
    if actor is not None: require_basic_slow_subphase(actor, step=update._basic_parent).capture_update(update)


def note_basic_slow_prefix(operation):
    actor = getattr(operation.step, "_slow_subphase", None)
    if actor is None: return
    require_basic_slow_subphase(actor, step=operation.step)
    if actor.phase not in ("active", "rejecting"):
        raise RuntimeError("Basic slow prefix crossed an unresolved local disposition")
    actor._prefix = operation.domain._learning_head


def retire_basic_slow_root_old(snapshot, restoration):
    """Data cleanup only, called AFTER genuine original S0 restoration ACKs."""
    from .basic_batch_snapshot import _SNAPSHOTS, _RESTORES
    actor = getattr(snapshot._step, "_slow_subphase", None)
    if actor is None: return
    require_basic_slow_subphase(actor, step=snapshot._step, snapshot=snapshot)
    if (snapshot not in _SNAPSHOTS or restoration not in _RESTORES or restoration.source is not snapshot
            or snapshot._restoration is not restoration or snapshot.phase != "restoring" or snapshot._fate is not None):
        raise TypeError("Basic slow metadata retirement has no actual original Root OLD receiver")
    actor.receipt = _Disposition(_KEY, actor, "root-aborted")
    _FATES[actor] = "root-aborted"
    actor.close()


__all__ = ["BasicSlowSubphase", "BasicSlowRestoreSource", "begin_basic_slow_subphase",
    "require_basic_slow_subphase", "require_basic_slow_capture", "require_basic_slow_restore", "require_basic_slow_accept",
    "require_basic_slow_close", "require_basic_slow_entry", "basic_slow_subphase_mutation_entry",
    "prepare_basic_slow_update", "note_basic_slow_prefix", "require_basic_slow_proposal",
    "retention_margin_shortfall", "is_basic_retention_margin_shortfall", "require_basic_slow_disposition",
    "retire_basic_slow_root_old"]
