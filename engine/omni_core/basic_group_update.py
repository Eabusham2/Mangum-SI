"""Explicit local, in-memory atomic Basic group replacement; NOT learning.

Only caller-supplied ternary tuples are accepted. Scales do not change. No RNG,
gradient, optimizer, per-edge strength, training or persistence journal exists
here. A successful receipt proves only THIS local packed-byte publication,
not a durable brain/root CAS, a completed turn or a training commit.

Cooperating readers/writers use the original owner's phase/claim lock. Original
buffers must also remain stable against foreign native/concurrent raw writes,
as for BasicReadSource. Overlap-only unions break every eight full groups and
are at most203 bytes; no resident decoded matrix/2-bit weight copy is made.
"""
from __future__ import annotations

import ctypes
import hashlib
import threading
from typing import NamedTuple
import weakref

import torch
from torch.autograd.graph import increment_version

from .basic_packed_owner import (BasicOwnerCleanupPending, BasicPackedOwner, BasicSourceIntegrityError,
    READ_WINDOW_BYTES, _Fence, _OWNERS, _safe_bytes, _tensor_binding)
from .basic_ternary_codec import replace_group_window
from .basic_ternary_layout import MAX_SAFE_INTEGER, group_bit_span


class BasicGroupReplacement(NamedTuple):
    stream: str
    group: int
    trits: tuple


class BasicGroupUpdateReceipt(NamedTuple):
    format: str
    owner_id: str
    before_epoch: int
    after_epoch: int
    requested_groups: int
    changed_bytes: int
    before_sha256: tuple
    after_sha256: tuple


class _Union(NamedTuple):
    name: str
    start: int
    before: bytes
    after: bytes
    mask: bytes


_KEY = object()
_ISSUED = weakref.WeakSet()
_CUSTODY = set()
_CONTROL_BYTES_PER_GROUP = 1024


def basic_group_update_scratch_bytes(group_count):
    """Existing simultaneous union/control reservation, not a fit grant."""
    if type(group_count) is not int or group_count < 0:
        raise ValueError("Basic update scratch needs its exact requested group count")
    return _safe_bytes(READ_WINDOW_BYTES + group_count * (_CONTROL_BYTES_PER_GROUP + 5 * 27))


def _write_bytes(destination, source):
    """Fixed native U8 write, never a callback/resource/dispatch authority."""
    if type(source) is not bytes or not 0 < len(source) <= 203:
        raise ValueError("Basic publication exceeded its exact bounded union")
    ctypes.memmove(destination, source, len(source))


def require_basic_group_update(value, owner):
    if (type(value) is not BasicGroupUpdate or value not in _ISSUED or value._owner is not owner
            or type(owner) is not BasicPackedOwner or owner not in _OWNERS):
        raise TypeError("Basic updates require their exact privately issued original owner")
    return value


def prepare_basic_group_update(owner, replacements, *, expected_epoch, _basic_parent=None):
    if type(owner) is not BasicPackedOwner or owner not in _OWNERS:
        raise TypeError("Basic group update has no original packed owner")
    if (type(replacements) is not tuple or not replacements or type(expected_epoch) is not int
            or not 0 <= expected_epoch < MAX_SAFE_INTEGER):
        raise ValueError("Basic update needs an immutable nonempty request and exact before epoch")
    # Validate borrowed immutable DATA without building unadmitted metadata.
    for item in replacements:
        if (type(item) is not BasicGroupReplacement or type(item.stream) is not str or item.stream not in ("weights", "bias")
                or type(item.group) is not int or type(item.trits) is not tuple):
            raise ValueError("Basic replacement has another closed group/trit representation")
        spec = owner.layout.weights if item.stream == "weights" else owner.layout.bias_stream
        if spec is None: raise ValueError("Basic bias group supplied to a bias-free owner")
        span = group_bit_span(spec, item.group)
        if len(item.trits) != span.trits or any(type(value) is not int or value not in (-1, 0, 1) for value in item.trits):
            raise ValueError("Basic replacement must supply every exact plain trit in its selected group")
    lock = owner._claim_lock
    if _basic_parent is not None:
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(_basic_parent, owner)
        _basic_parent.require_update_preparation(owner)
    if not lock.acquire(blocking=False): raise RuntimeError("Basic owner has another active claim")
    try:
        allowed_phase = "idle" if _basic_parent is None else "basic-learning"
        if (owner._closed or owner._phase != allowed_phase or owner._closing_call or owner.training
                or owner._active_source is not None or owner._load_source is not None
                or owner._active_update is not None or owner.mutation_epoch != expected_epoch):
            raise RuntimeError("Basic update refused an active/foreign/stale before epoch")
        if torch.is_grad_enabled(): raise RuntimeError("Basic explicit packed mutation requires no_grad; no training adapter exists")
        update = BasicGroupUpdate(_KEY, owner, replacements, expected_epoch)
        update._basic_parent = _basic_parent
        owner._active_update, owner._phase = update, "update-preparation"
    finally:
        lock.release()
    try:
        update._prepare()
        return update
    except BaseException as error:
        try: update.close()
        except BaseException as cleanup:
            cleanup.retirement_owner, cleanup.operation_error = update, error
            raise cleanup from error
        raise


def prepare_basic_learning_group_update(owner, source):
    """Exact actual-step source; one <=128-trit replacement lives at a time."""
    from .basic_learning import require_basic_proposal_source
    require_basic_proposal_source(source, owner)
    # Closed actual router proposal shares this real Step/union publication;
    # it is not a fabricated autograd/Standard binding or second optimizer.
    step = source.step
    step.require_update_preparation(owner)
    with owner._claim_lock:
        if (owner._phase != "basic-learning" or owner._active_source is not None
                or owner._active_update is not None or owner._closing_call):
            raise RuntimeError("Basic streamed proposal has no actual original idle learning claim")
        update = BasicGroupUpdate(_KEY, owner, (), owner.mutation_epoch)
        update._basic_parent, update._learning_source = step, source
        owner._active_update, owner._phase = update, "update-preparation"
        step.retain_preparing_proposal(update)
    try:
        update._prepare()
        return update
    except BaseException as error:
        try: update.close()
        except BaseException as cleanup:
            cleanup.operation_error, cleanup.retirement_owner = error, update
            raise cleanup from error
        raise


class BasicGroupUpdate:
    """Same-thread exact union custody with monotonic local publication fate."""
    def __init__(self, key, owner, request, epoch):
        if key is not _KEY: raise TypeError("Basic group updates require their actual owner issuer")
        self._owner, self._request, self._before_epoch = owner, request, epoch
        self._lock, self._pager, self._policy = owner._claim_lock, owner._pager, owner._policy
        self._thread, self._phase, self._busy, self._closed = threading.get_ident(), "preparing", False, False
        self._pin, self._fence, self._lease, self._registry = None, None, None, None
        self._metadata, self._bindings, self._before_seal = None, None, None
        self._after_seal, self._unions, self._version_targets, self._receipt = None, (), (), None
        self._fate_bindings, self._fate, self._pin_closing = None, None, False
        self._before_state, self._after_state = owner._canonical_state, None
        self._after_bindings, self._pair_ready = None, False
        self._basic_parent = None
        self._learning_source = None
        _ISSUED.add(self)
        _CUSTODY.add(self)

    @property
    def phase(self): return self._phase

    @property
    def receipt(self):
        require_basic_group_update(self, self._owner)
        if self._fate != "committed": raise RuntimeError("Basic update has no known local publication")
        return self._receipt

    def _identity(self):
        owner = self._owner
        require_basic_group_update(self, owner)
        if (threading.get_ident() != self._thread or self._closed or owner._active_update is not self
                or owner._closed or owner._claim_lock is not self._lock):
            raise RuntimeError("Basic update lost its original thread/active claim")
        return owner

    def _registered(self, *, original_versions):
        owner = self._identity()
        if (owner._pager is not self._pager or owner._policy is not self._policy
                or owner._native_core_pager is not self._pager or self._pager._closed
                or self._pager.shared_resource_policy is not self._policy
                or self._pager._owners.get(owner) is not self._registry):
            raise BasicSourceIntegrityError("Basic update lost its original registered pager/policy")
        current = tuple((name, _tensor_binding(value)) for name, value in owner._canonical())
        expected = self._bindings if original_versions else self._fate_bindings
        if current != expected:
            raise BasicSourceIntegrityError("Basic update's original registered buffers/versions changed")
        state = self._after_state if self._fate == "committed" else self._before_state
        if owner._canonical_state is not state or owner._metadata() != self._metadata[:-2] + (id(state), state[0]):
            raise BasicSourceIntegrityError("Basic update's original owner/layout/control binding changed")
        return owner

    def _prepare(self):
        owner = self._identity()
        self._pin = self._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self._policy)
        self._registry = self._pager._owners[owner]
        values = owner._canonical()
        self._bindings = tuple((name, _tensor_binding(value)) for name, value in values)
        self._metadata = owner._metadata()
        self._fence = _Fence(tuple(value for _name, value in values))
        self._fence.enter()
        self._before_seal = owner._digests()
        if self._before_seal != owner._canonical_digest:
            raise BasicSourceIntegrityError("Basic update's original learned bytes changed before admission")
        # At most27B per requested group, with conservative simultaneous
        # mutable/immutable copies and per-group structural/control metadata.
        request_count = len(self._request) if self._learning_source is None else self._learning_source.group_count
        amount = basic_group_update_scratch_bytes(request_count)
        self._busy = True
        try: self._lease = self._policy.reserve_ram(amount, "Basic explicit group union staging")
        finally: self._busy = False
        self._require_before()
        groups, seen = [], set()
        requested = self._request if self._learning_source is None else self._learning_source.descriptors()
        for item in requested:
            key = item.stream, item.group
            if key in seen: raise ValueError("Basic update cannot replace one group twice")
            seen.add(key)
            spec = owner.layout.weights if item.stream == "weights" else owner.layout.bias_stream
            span = group_bit_span(spec, item.group)
            groups.append(("_basic_codes" if item.stream == "weights" else "_basic_bias_codes", item.group, spec, span, item.trits))
        groups.sort(key=lambda item: (item[0], item[3].byte_start))
        buffers, unions, position = dict(owner._canonical()), [], 0
        while position < len(groups):
            name, _group, _spec, span, _trits = groups[position]
            start, stop, end = span.byte_start, span.byte_start + span.byte_count, position + 1
            while end < len(groups) and groups[end][0] == name and groups[end][3].byte_start < stop:
                stop = max(stop, groups[end][3].byte_start + groups[end][3].byte_count)
                end += 1
            if stop - start > 203: raise RuntimeError("Basic overlap-only union exceeded proven radix3 bound")
            before = bytes(owner._read_bytes(buffers[name], start, stop - start))
            candidate, mask = bytearray(before), bytearray(stop - start)
            for _name, group, spec, selected, trits in groups[position:end]:
                offset = selected.byte_start - start
                if self._learning_source is not None:
                    trits = self._learning_source.replacement("weights" if _name == "_basic_codes" else "bias",
                        group, spec, selected, memoryview(candidate)[offset:offset + selected.byte_count])
                from .basic_tables import require_table_replacement
                require_table_replacement(owner, "weights" if _name == "_basic_codes" else "bias", selected, trits)
                encoded = replace_group_window(spec, group, memoryview(candidate)[offset:offset + selected.byte_count], trits)
                candidate[offset:offset + selected.byte_count] = encoded
                selected_mask = (((1 << selected.rank_bits) - 1) << selected.bit_shift).to_bytes(selected.byte_count, "little")
                for index, value in enumerate(selected_mask): mask[offset + index] |= value
            after, frozen_mask = bytes(candidate), bytes(mask)
            if any((old ^ new) & ~allowed for old, new, allowed in zip(before, after, frozen_mask)):
                raise BasicSourceIntegrityError("Basic candidate changed unselected neighboring bits")
            unions.append(_Union(name, start, before, after, frozen_mask))
            position = end
        self._unions = tuple(unions)
        self._after_seal = self._candidate_seal()
        changed = sum(old != new for union in unions for old, new in zip(union.before, union.after))
        after_epoch = self._before_epoch + bool(changed)
        self._receipt = BasicGroupUpdateReceipt("omni-basic-local-group-publication-v1", owner.owner_id,
            self._before_epoch, after_epoch, request_count, changed,
            tuple((name, digest.hex()) for name, digest in self._before_seal),
            tuple((name, digest.hex()) for name, digest in self._after_seal))
        touched = {union.name for union in unions if union.before != union.after}
        self._version_targets = tuple(value for name, value in values if name in touched)
        self._after_state = (after_epoch, self._after_seal) if changed else self._before_state
        self._after_bindings = tuple((name, binding[:-1] + (binding[-1] + int(name in touched),))
            for name, binding in self._bindings)
        from .basic_parameter_diagnostics import prepare_basic_parameter_update
        self._busy=True
        try:
            if self._basic_parent is not None and self._basic_parent._slow_subphase is not None:
                from .basic_slow_subphase import prepare_basic_slow_update
                prepare_basic_slow_update(self)
            prepare_basic_parameter_update(self)
        finally:self._busy=False
        self._require_before()
        self._phase, owner._phase = "prepared", "update-prepared"

    def _candidate_seal(self):
        owner, result = self._owner, []
        for name, tensor in owner._canonical():
            selected = tuple(union for union in self._unions if union.name == name)
            digest, index = hashlib.sha256(), 0
            for start in range(0, tensor.numel(), READ_WINDOW_BYTES):
                count = min(READ_WINDOW_BYTES, tensor.numel() - start)
                block = owner._read_bytes(tensor, start, count)
                while index < len(selected) and selected[index].start + len(selected[index].after) <= start: index += 1
                current = index
                while current < len(selected) and selected[current].start < start + count:
                    union = selected[current]
                    lower, upper = max(start, union.start), min(start + count, union.start + len(union.after))
                    block[lower - start:upper - start] = memoryview(union.after)[lower - union.start:upper - union.start]
                    current += 1
                digest.update(block)
            result.append((name, digest.digest()))
        return tuple(result)

    def _require_before(self):
        owner = self._registered(original_versions=True)
        self._pin.require()
        if owner.mutation_epoch != self._before_epoch or owner._digests() != self._before_seal:
            raise BasicSourceIntegrityError("Basic update rejected stale epoch/raw preimages")
        return owner

    def validate(self):
        if self._phase != "prepared" or self._busy:
            raise RuntimeError("Basic update is not an idle prepared publication")
        self._require_before()
        return self

    def _copy(self, *, restore):
        buffers = dict(self._owner._canonical())
        for union in self._unions:
            data = union.before if restore else union.after
            if union.before != union.after:
                _write_bytes(buffers[union.name].data_ptr() + union.start, data)

    def apply(self):
        require_basic_group_update(self, self._owner)
        if self._fate == "committed": return self._receipt  # Fixed LOCAL result only, never a new grant.
        owner = self._identity()
        if self._pair_ready and owner._canonical_state is self._after_state:
            self._acknowledge_pair()
            return self._receipt
        if self._phase != "prepared" or self._busy or torch.is_grad_enabled():
            raise RuntimeError("Basic publication requires its idle prepared no_grad capability")
        with self._pager._lock, self._lock:
            self.validate()
            self._busy, self._phase, owner._phase = True, "applying", "update-applying"
            try:
                self._copy(restore=False)
                if owner._digests() != self._after_seal:
                    raise BasicSourceIntegrityError("Basic complete candidate pair failed raw readback")
                # Documented actual version API for custom raw native writes.
                # Operands were prebound; this has no Torch dispatch/RCC hook.
                if self._version_targets: increment_version(self._version_targets)
                if tuple((name, _tensor_binding(value)) for name, value in owner._canonical()) != self._after_bindings:
                    raise BasicSourceIntegrityError("Basic native write has an unexpected physical version transition")
                self._pair_ready = True
                # ONE authoritative preallocated pointer, not two attribute
                # stores that a signal could split into epoch/seal halves.
                owner._canonical_state = self._after_state
                self._acknowledge_pair()
                return self._receipt
            except BaseException as error:
                if self._pair_ready and owner._canonical_state is self._after_state:
                    self._acknowledge_pair()
                    error.retirement_owner = self
                    raise
                self._phase, owner._phase = "incomplete", "update-incomplete"
                try: self._restore()
                except BaseException as rollback:
                    rollback.retirement_owner, rollback.operation_error = self, error
                    raise rollback from error
                raise
            finally: self._busy = False

    def _acknowledge_pair(self):
        require_basic_group_update(self, self._owner)
        if not self._pair_ready or self._after_state is None or self._owner._canonical_state is not self._after_state:
            raise RuntimeError("Basic local pair has not actually reached its publication point")
        self._fate_bindings = self._after_bindings
        self._fate, self._phase, self._owner._phase = "committed", "committed", "update-committed"
        from .basic_parameter_diagnostics import acknowledge_basic_parameter_update
        acknowledge_basic_parameter_update(self)

    def _restore(self):
        owner = self._identity()
        if self._fate == "committed": raise RuntimeError("known local publication cannot be Stop-undone")
        # Own canonical storage identities, not an arbitrary replacement
        # buffer, are the ONLY allowed rollback targets. Versions may have
        # advanced from a partial real version-bump; never decrement them.
        current = tuple((name, _tensor_binding(value)) for name, value in owner._canonical())
        if (self._pager._owners.get(owner) is not self._registry or owner._pager is not self._pager
                or owner._native_core_pager is not self._pager or owner._policy is not self._policy
                or owner._canonical_state is not self._before_state
                or owner._metadata() != self._metadata
                or tuple((name, binding[:-1]) for name, binding in current)
                != tuple((name, binding[:-1]) for name, binding in self._bindings)
                or any(binding[-1] not in (old[-1], after[-1])
                    for (_name, binding), (_old_name, old), (_after_name, after)
                    in zip(current, self._bindings, self._after_bindings))):
            raise BasicOwnerCleanupPending(self, BasicSourceIntegrityError("Basic rollback lost its original byte union"))
        self._copy(restore=True)
        if owner._digests() != self._before_seal:
            raise BasicOwnerCleanupPending(self, BasicSourceIntegrityError("Basic rollback has not restored the exact original pair"))
        # The before state was never replaced. Physical counters can advance
        # from a failed real native version call; they are never decremented.
        self._fate_bindings = tuple((name, _tensor_binding(value)) for name, value in owner._canonical())
        self._fate, self._phase, owner._phase = "aborted", "aborted", "update-aborted"
        from .basic_parameter_diagnostics import acknowledge_basic_parameter_update
        acknowledge_basic_parameter_update(self)

    def rollback(self):
        owner = self._identity()
        if self._pair_ready and owner._canonical_state is self._after_state:
            self._acknowledge_pair()
        if self._fate == "committed": raise RuntimeError("known local publication cannot be Stop-undone")
        if self._busy: raise RuntimeError("Basic rollback cannot reenter an active callback/publication")
        if self._phase == "aborted": return
        if self._phase == "prepared":
            self.validate()
            self._fate, self._phase, owner._phase = "aborted", "aborted", "update-aborted"
            self._fate_bindings = self._bindings
            return
        if self._phase != "incomplete": raise RuntimeError("Basic rollback has no same-publication partial union")
        with self._pager._lock, self._lock:
            self._busy = True
            try: self._restore()
            finally: self._busy = False

    def close(self):
        if self._closed: return
        owner = self._identity()
        if self._busy: raise RuntimeError("Basic update cannot close inside its own callback/publication")
        if self._pair_ready and owner._canonical_state is self._after_state:
            self._acknowledge_pair()
        if self._phase in ("applying", "incomplete"):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic partial publication requires exact rollback, not cleanup acknowledgement"))
        if self._fate is None:
            self._fate = "aborted"
            self._fate_bindings = self._bindings
        self._busy, owner._phase = True, "update-closing"
        integrity = None
        try:
            if not self._pin_closing and self._before_seal is not None:
                try:
                    self._registered(original_versions=False)
                    if owner._digests() != (self._after_seal if self._fate == "committed" else self._before_seal):
                        raise BasicSourceIntegrityError("Basic cleanup found changed publication bytes")
                except BaseException as error: integrity = error
            if self._lease is not None:
                self._lease.release()
                self._lease = None
            if not self._pin_closing and self._before_seal is not None:
                try:
                    self._registered(original_versions=False)
                    if owner._digests() != (self._after_seal if self._fate == "committed" else self._before_seal):
                        raise BasicSourceIntegrityError("Basic cleanup callback changed publication bytes")
                except BaseException as error:
                    if integrity is None: integrity = error
            self._pin_closing = True
            if self._pin is not None:
                self._pin.close()
                self._pin = None
            if self._fence is not None:
                self._fence.close()
                self._fence = None
            self._request, self._unions, self._version_targets = (), (), ()
            self._learning_source = None
            with self._lock:
                if owner._active_update is not self: raise RuntimeError("Basic cleanup refuses a foreign active update")
                if self._basic_parent is not None:
                    from .basic_learning import require_basic_learning_step
                    require_basic_learning_step(self._basic_parent, owner)
                    owner._active_update, owner._phase = None, "basic-learning"
                else:
                    owner._active_update, owner._phase = None, "idle"
            self._closed, self._phase = True, "closed"
            _CUSTODY.discard(self)
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False
        if integrity is not None: raise integrity

    def retry_cleanup(self): self.close()

    def __enter__(self): return self.validate()

    def __exit__(self, _kind, error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if error is not None: cleanup.operation_error = error
            raise


__all__ = ["BasicGroupReplacement", "BasicGroupUpdate", "BasicGroupUpdateReceipt", "basic_group_update_scratch_bytes"]


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
