"""Existing sparse journal, with Basic's actual radix3/F16 interpretation.

Only the named core roots are measured. This is not a rollback/Source issuer,
does not measure VSA memory, and never constructs a float weight matrix. The
same existing SQLite original-byte table retains first-before bytes; at most
one128-trit logical group is decoded while measuring its final net distance.
"""
from __future__ import annotations

import array
import math
import struct
import threading
import weakref

import torch

from .basic_packed_owner import BasicPackedOwner, BasicSourceIntegrityError
from .basic_substrate import _Admission
from .basic_ternary_layout import BASIC_TERNARY_FORMAT, group_bit_span
from .basic_ternary_codec import _group_rank, _valid_scale_bits
from .offload import ResourcePolicy
from .shared_resource_ledger import SharedResourceLedger


SCOPE = {"format": "basic-core-module-net-delta-v1", "modules": ["decoder", "memory_bridge", "idea_adapter", "liquid"],
    "packedUnit": "physical-radix3-trit-times-own-F16-shared-scale", "floatingUnit": "none",
    "substrateDeltaMeasured": False, "includesVsaVectors": False, "includesSparseEdges": False}
FLAGS = ("basic_encoding", "basic_stream", "basic_scale_name", "basic_scale_sha256", "basic_logical_count")
_TICKETS = weakref.WeakKeyDictionary()
_CUSTODY = set()
_BLOCK = 4096
_SPILL_RESERVE, _LEDGER_RESERVE = ResourcePolicy.reserve_spill, SharedResourceLedger.reserve


class _SqliteSpill:
    """This journal's exact pre-return grant, never a synthetic disk budget."""
    def __init__(self, helper, amount, purpose):
        self.helper, self.policy, self.amount, self.purpose = helper, helper.require().resource_policy, amount, purpose
        self.lease, self.pending, self.error = None, True, None

    def acquire(self):
        from .offload import ResourcePolicy, _PolicyResourceLease, NeuralStateResourcePause
        from .shared_resource_ledger import SharedAllocationLease, SharedQuotaPause
        try:
            lease = self.policy.reserve_spill(self.amount, self.purpose)
            if (type(lease) is not _PolicyResourceLease or type(lease._lease) is not SharedAllocationLease
                    or lease._lease.ledger is not self.policy.shared_ledger or lease._lease.kind != "spill"):
                raise TypeError("Basic diagnostic SQLite returned a foreign spill grant")
            self.lease, self.pending = lease, False
        except BaseException as error:
            self.error = error
            trace = error.__traceback__
            while trace is not None:
                frame, values = trace.tb_frame, trace.tb_frame.f_locals
                if (frame.f_code is _SPILL_RESERVE.__code__ and values.get("self") is self.policy
                        and values.get("estimated_bytes") == self.amount and values.get("operation") == self.purpose):
                    raw = values.get("lease")
                    if type(raw) is SharedAllocationLease and raw.ledger is self.policy.shared_ledger and raw.kind == "spill":
                        self.lease, self.pending = raw, False
                    elif type(error) is NeuralStateResourcePause and "ledger" not in values and "lease" not in values:
                        self.pending = False  # Canonical physical-disk preflight, before a ledger effect.
                trace = trace.tb_next
            if self.pending and type(error) is NeuralStateResourcePause and type(error.__cause__) is SharedQuotaPause:
                trace = error.__cause__.__traceback__
                while trace is not None:
                    frame, values = trace.tb_frame, trace.tb_frame.f_locals
                    if (frame.f_code is _LEDGER_RESERVE.__code__ and values.get("self") is self.policy.shared_ledger
                            and values.get("owner") == self.policy.shared_resource_owner_id and values.get("kind") == "spill"
                            and values.get("byte_count") == self.amount):
                        token = values.get("token")
                        if type(token) is str and len(token) == 32:
                            with self.policy.shared_ledger._transaction() as db:
                                if db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone() is None:
                                    self.pending = False
                    trace = trace.tb_next
            raise
        return self

    def close(self):
        if self.pending:
            from .basic_packed_owner import BasicOwnerCleanupPending
            raise BasicOwnerCleanupPending(self.helper.require(), self.error or RuntimeError("Basic diagnostic spill return remains unknown"))
        if self.lease is not None: self.lease.release(); self.lease = None


def basic_inventory(roots):
    from .basic_parameter_accounting import basic_module_owners
    selection = basic_module_owners(tuple(root for _prefix, root in roots))
    if selection is None: return None
    _domain, owners = selection
    result = {}
    for path, owner in owners:
        digests = dict(owner._canonical_state[1])
        for stream, codes, scales, spec in (("weights", "_basic_codes", "_basic_scales_le", owner.layout.weights),
                ("bias", "_basic_bias_codes", "_basic_bias_scales_le", owner.layout.bias_stream)):
            if spec is None: continue
            value = owner._buffers[codes]
            key = path + "." + codes
            result[key] = {"kind": "packed", "key": key, "module": owner, "name": codes,
                "shape": tuple(value.shape), "elements": value.numel(), "basic_encoding": BASIC_TERNARY_FORMAT,
                "basic_stream": stream, "basic_scale_name": scales, "basic_scale_sha256": digests[scales].hex(),
                "basic_logical_count": spec.count}
    return result


def attach_basic_journal(journal):
    if not any(item.get("basic_encoding") for item in journal.original.values()): return None
    if journal.include_state:
        raise TypeError("Basic's actual enclosing beforeimage, not a diagnostic, owns rollback")
    from .offload import ResourcePolicy
    if type(journal.resource_policy) is not ResourcePolicy:
        raise TypeError("Basic diagnostics need their actual original resource policy")
    helper = object.__new__(_BasicJournal)
    journal._basic = helper  # Original journal retains real pre-return quota custody.
    _CUSTODY.add(journal)
    try: helper.__init__(journal)
    except BaseException as error:
        error.retirement_owner = journal
        raise
    journal.scope = {**SCOPE, "modules": [prefix for prefix, _root in journal.roots]}
    return helper


class _BasicJournal:
    def __init__(self, journal):
        from .offload import ResourcePolicy
        if type(journal.resource_policy) is not ResourcePolicy:
            raise TypeError("Basic diagnostics need their actual original resource policy")
        self.journal, self.thread, self.closed = weakref.ref(journal), threading.get_ident(), False
        self.spill, self.sidecar = None, None
        self.admission = _Admission(journal.resource_policy)
        original = tuple((key, item["module"], item["module"]._canonical_state) for key, item in journal.original.items())
        self.admission.reserve(1024 * 1024 + len(original) * 8192, "Basic existing sparse diagnostic metadata and bounded logical groups")
        current = basic_inventory(journal.roots)
        if current is None or not set(journal.original) <= set(current) or any(
                current[key]["module"] is not owner or owner._canonical_state is not state for key, owner, state in original):
            raise BasicSourceIntegrityError("Basic diagnostic source changed across original metadata admission")
        for item in journal.original.values(): mark_basic_version(item)

    def require(self):
        journal = self.journal()
        if journal is None or self.closed or journal.closed or self.thread != threading.get_ident() or journal._basic is not self:
            raise RuntimeError("Basic sparse diagnostic lost its actual original journal lifetime")
        return journal

    def capture(self, update):
        journal = self.require()
        owner = update._owner
        items = []
        for union in update._unions:
            item = journal.by_module.get((id(owner), union.name))
            if item is None: continue  # Newly appended coordinates have a genuine absent-zero baseline.
            current = owner._buffers[union.name]
            if owner._canonical_state is not item["basic_state"]:
                raise BasicSourceIntegrityError("Basic diagnostic missed an actual prior canonical-pair publication")
            changed = [offset for offset, (before, after) in enumerate(zip(union.before, union.after)) if before != after]
            if changed:
                journal._open()
                blocks = {}
                for offset in changed:
                    block, lane = divmod(union.start + offset, _BLOCK)
                    blocks.setdefault(block, []).append((lane, union.before[offset]))
                for block, additions in blocks.items():
                    row = journal.database.execute("SELECT positions,codes FROM original WHERE owner=? AND block=?", (item["key"], block)).fetchone()
                    saved = {}
                    if row is not None:
                        positions = array.array("H"); positions.frombytes(row[0]); saved.update(zip(positions, row[1]))
                    for lane, before in additions: saved.setdefault(lane, before)
                    positions = sorted(saved)
                    encoded = array.array("H", positions).tobytes()
                    codes = bytes(saved[position] for position in positions)
                    journal.reserve_disk(131072 + 3 * (len(encoded) + len(codes)), "Basic first-original radix3 diagnostic bytes")
                    if self.spill is not None or self.sidecar is not None:
                        raise RuntimeError("Basic diagnostic retains an unfinished original SQLite spill")
                    path = journal.private_directory / "changed.sqlite"
                    amount = path.stat().st_size + 131072 + 3 * (len(encoded) + len(codes))
                    self.spill = _SqliteSpill(self, amount, "Basic existing sparse diagnostic database growth")
                    self.spill.acquire(); self.spill.lease.bind_path(path)
                    self.sidecar = _SqliteSpill(self, amount, "Basic existing diagnostic SQLite transaction")
                    self.sidecar.acquire(); self.sidecar.lease.bind_path(journal.private_directory / "changed.sqlite-journal")
                    journal.database.execute("INSERT OR REPLACE INTO original VALUES (?,?,?,?)", (item["key"], block, encoded, codes))
                    journal.database.commit()
                    self.spill.lease.commit(path=path)
                    self.sidecar.close(); self.sidecar = None
                    self.spill.close(); self.spill = None
        after_bindings = dict(update._after_bindings)
        for (identity, _name), item in journal.by_module.items():
            if identity != id(owner): continue
            after = after_bindings[item["name"]]
            scale = after_bindings[item["basic_scale_name"]]
            items.append((item, (after[0], after[-1]), (scale[0], scale[-1]), update._after_state))
        return tuple(items)

    def _groups(self, item, spec):
        journal, last = self.require(), -1
        # One existing4KiB sparse row has at most164 neighboring flat groups.
        # No set/list grows with the whole model or the lifetime change count.
        for block, encoded, _codes in journal._rows(item["key"]):
            positions = array.array("H"); positions.frombytes(encoded)
            groups = set()
            for lane in positions:
                absolute = block * _BLOCK + lane
                bit = absolute * 8
                for group in range(max(0, bit // 203 - 1), min(spec.groups, (bit + 7) // 203 + 2)):
                    span = group_bit_span(spec, group)
                    if span.byte_start <= absolute < span.byte_start + span.byte_count: groups.add(group)
            for group in sorted(groups):
                if group > last:
                    yield group
                    last = group

    def delta_norm(self):
        journal = self.require()
        current = basic_inventory(journal.roots)
        if current is None: raise BasicSourceIntegrityError("Basic diagnostic lost its actual registered roots")
        total = 0.0
        for key, item in current.items():
            owner = item["module"]
            original = journal.original.get(key)
            spec = owner.layout.weights if item["basic_stream"] == "weights" else owner.layout.bias_stream
            if original is not None:
                if (owner is not original["module"] or item["shape"] != original["shape"]
                        or any(item[flag] != original[flag] for flag in FLAGS)
                        or owner._canonical_state is not original["basic_state"]):
                    raise BasicSourceIntegrityError("Basic diagnostic source/scale/frontier changed outside its actual writer")
                value = owner._buffers[item["name"]]
                scale_value = owner._buffers[item["basic_scale_name"]]
                for tensor, observed, name in ((value, original["observed"], item["name"]),
                        (scale_value, original["basic_scale_observed"], item["basic_scale_name"])):
                    if (id(tensor), int(tensor._version)) != observed:
                        # A real registered pager may replace storage without
                        # changing one logical byte. Same-storage writes still
                        # require their actual publication/restoration ACK.
                        if id(tensor) == observed[0] or owner._digest(tensor) != dict(owner._canonical_state[1])[name]:
                            raise BasicSourceIntegrityError("Basic diagnostic observed an unjournaled canonical write")
                selected = self._groups(original, spec)
            else:
                selected = range(spec.groups)
            for group in selected:
                span = group_bit_span(spec, group)
                now = bytes(owner._read_bytes(owner._buffers[item["name"]], span.byte_start, span.byte_count))
                before = bytearray(now)
                if original is not None:
                    for block in range(span.byte_start // _BLOCK, (span.byte_start + span.byte_count - 1) // _BLOCK + 1):
                        if journal.database is None: continue
                        row = journal.database.execute("SELECT positions,codes FROM original WHERE owner=? AND block=?", (key, block)).fetchone()
                        if row is None: continue
                        positions = array.array("H"); positions.frombytes(row[0])
                        for lane, code in zip(positions, row[1]):
                            offset = block * _BLOCK + lane - span.byte_start
                            if 0 <= offset < len(before): before[offset] = code
                rank, prior = _group_rank(now, span), 0 if original is None else _group_rank(before, span)
                raw_scale = owner._read_bytes(owner._buffers[item["basic_scale_name"]], 2 * group, 2)
                _valid_scale_bits(raw_scale[0] | raw_scale[1] << 8)
                scale = struct.unpack("<e", raw_scale)[0]
                square = 0
                for _ in range(span.trits):
                    rank, trit = divmod(rank, 3)
                    if original is None: delta = trit - 1
                    else:
                        prior, old = divmod(prior, 3); delta = trit - old
                    square += delta * delta
                total += square * scale * scale
        if set(journal.original) - set(current):
            raise BasicSourceIntegrityError("Basic diagnostic original coordinate disappeared")
        return math.sqrt(total)

    def close(self):
        if self.closed: return
        journal = self.journal()
        if journal is None: raise RuntimeError("Basic diagnostic cleanup lost its original journal")
        from .parameter_diagnostics import _OBSERVERS
        _OBSERVERS.set(tuple(value for value in _OBSERVERS.get() if value is not journal))
        if journal.database is not None: journal.database.close(); journal.database = None
        if journal.private_directory is not None:
            for name in ("changed.sqlite", "changed.sqlite-journal"): (journal.private_directory / name).unlink(missing_ok=True)
            journal.private_directory.rmdir(); journal.private_directory = None
        if self.sidecar is not None: self.sidecar.close(); self.sidecar = None
        if self.spill is not None: self.spill.close(); self.spill = None
        if journal._disk_quota is not None: journal._disk_quota.release(); journal._disk_quota = None
        for quota in journal._sidecar_quotas: quota.release()
        journal._sidecar_quotas.clear()
        journal.original.clear(); journal.by_module.clear(); journal.roots = ()
        self.admission.close()
        journal.reserve_ram = journal.reserve_disk = journal.resource_policy = None
        journal.closed, self.closed = True, True
        _CUSTODY.discard(journal)


def mark_basic_version(item):
    if item.get("basic_encoding") != BASIC_TERNARY_FORMAT: return False
    owner = item["module"]
    if type(owner) is not BasicPackedOwner: raise TypeError("Basic diagnostic cannot relabel a legacy packed owner")
    target = owner._buffers[item["name"]]
    item["observed"], item["basic_state"] = (id(target), int(target._version)), owner._canonical_state
    scale = owner._buffers[item["basic_scale_name"]]
    item["basic_scale_observed"] = id(scale), int(scale._version)
    return True


def prepare_basic_parameter_update(update):
    from .basic_group_update import require_basic_group_update
    from .parameter_diagnostics import _OBSERVERS
    require_basic_group_update(update, update._owner)
    if update in _TICKETS: raise RuntimeError("Basic diagnostic update preparation cannot be repeated")
    # No ticket owns an update/Root. Each existing journal already owns its
    # real RAM/SQLite lifetime, including preparation failure/unknown return.
    ticket = []; _TICKETS[update] = ticket
    for observer in _OBSERVERS.get():
        helper = getattr(observer, "_basic", None)
        if helper is not None:
            ticket.extend(helper.capture(update))
        else:
            for union in update._unions:
                observer.before_write(update._owner, update._owner._buffers[union.name], union.after, union.start)


def acknowledge_basic_parameter_update(update):
    """Callback-free actual-pair bookkeeping; NOT a commit/rollback grant."""
    ticket = _TICKETS.get(update)
    if ticket is None: return
    if update._fate not in ("committed", "aborted"):
        raise RuntimeError("Basic diagnostic acknowledgement precedes its actual known local pair")
    state = update._after_state if update._fate == "committed" else update._before_state
    if update._owner._canonical_state is not state:
        raise BasicSourceIntegrityError("Basic diagnostic acknowledgement lost its actual selected canonical pair")
    for item, observed, scale_observed, after in ticket:
        if update._fate == "committed":
            item["observed"], item["basic_scale_observed"], item["basic_state"] = observed, scale_observed, after
        else: mark_basic_version(item)


def acknowledge_basic_parameter_restoration(snapshot, owner):
    from .basic_batch_snapshot import _SNAPSHOTS, _RESTORES
    from .parameter_diagnostics import _OBSERVERS
    actor = snapshot._restoration
    if (snapshot not in _SNAPSHOTS or actor not in _RESTORES or actor.source is not snapshot
            or snapshot.phase != "restoring" or snapshot._fate is not None
            or owner._canonical_state is not snapshot._states[owner]
            or snapshot._expected_states[owner] is not snapshot._states[owner]):
        raise TypeError("Basic diagnostic restoration acknowledgement has no actual original beforeimage")
    for journal in _OBSERVERS.get():
        if getattr(journal, "_basic", None) is not None:
            for (identity, _name), item in journal.by_module.items():
                if identity == id(owner): mark_basic_version(item)


__all__ = ["SCOPE", "FLAGS", "basic_inventory", "attach_basic_journal", "mark_basic_version",
    "prepare_basic_parameter_update", "acknowledge_basic_parameter_update", "acknowledge_basic_parameter_restoration"]
