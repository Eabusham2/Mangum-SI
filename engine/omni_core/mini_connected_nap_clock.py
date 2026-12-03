"""Stock Nap cadence on the exact private joined Mini factor coordinates."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import math
import uuid

import torch

from .mini_connected_learning import _joined_qat
from .mini_connected_nap import (_bounded_objective, _private_activity, _record_derivatives, _targets)
from .mini_connected_nap_teacher import _all_owner_seals
from .mini_native_linear import MiniNativeLinear
from .nap_core_targets import _build_nap_groups
from .nap_gradients import NapGradientRecord, _GROUP, _WINDOW, _backward, _record_sha256
from .nap_sampling import _policy_source_in_eval, policy_source_identity
from .nap_timescales import NapObservationClock
from .parameter_diagnostics import native_parameter_read_only


@contextmanager
def _qat(domain):
    if domain.checkpoint.links is not None:
        with _joined_qat(domain.brain, domain.cortex._hosts, domain.checkpoint.links) as updates:
            yield updates
        return
    from .mini_native_linear import mini_owner_learning
    host, = domain.cortex._hosts
    selected = {id(node) for node in domain.brain.decoder.modules()}
    with mini_owner_learning(host.memory.pager, tuple((owner, owner.revision) for owner in host.owners())) as updates:
        yield tuple(update for update in updates if id(update._owner) in selected)


def _sealed_selection(targets, stopped):
    digest, seals = sha256(b"omni-mini-nap-group-master-source-1\0"), []
    for path, owner in targets:
        if stopped():
            raise InterruptedError("Connected Mini Nap stopped before its native group boundary")
        pager = owner._pager
        with owner._exclusive(pager), owner._pin(pager) as pin:
            seal = owner._publication
            owner._verify_digests(dict(pin.buffers), seal)
            digest.update(json.dumps((path, seal.revision, seal.digests), separators=(",", ":")).encode("utf-8"))
            seals.append(seal)
    return tuple(seals), digest.hexdigest()


def _new_record(backend, schemas, names, source):
    allowance = _WINDOW + sum((count + _GROUP - 1) // _GROUP * 4096 for _path, _role, count in schemas)
    return NapGradientRecord(backend.brain.resource_policy, backend.lifetime.work_directory, schemas, source,
        allowance, selected_owners=tuple((path, *backend.census[path]) for path in sorted(names)))


class _MiniDomain:
    def __init__(self, lifetime, intervals, *, targets=None, groups=None, temporary=False):
        self.lifetime, self.brain, self.stopped = lifetime, lifetime.readout, lifetime.stopped
        self.checkpoint, self.cortex = lifetime.checkpoint, lifetime.cortex
        self.captures, self.recycled = {}, 0
        self.failed = False
        lifetime.require_parent(verify_parameters=True)
        if (lifetime.work_directory is None or self.brain.decoder is not self.checkpoint.decoder
                or not getattr(lifetime, "_solo", False) and self.checkpoint.decoder is lifetime.brain.decoder
                or self.brain.resource_policy is not lifetime.brain.resource_policy):
            raise ValueError("Connected Mini clocks require a separate, actual same-owner candidate")
        with torch.inference_mode(False), torch.enable_grad(), _private_activity(self.brain) as paths, \
                _qat(self) as updates:
            census, streams, _seal = _targets(self.brain.decoder, paths, updates)
            self.census = census
            self.schema = tuple((path, role, value.numel()) for path, role, value in streams)
            from .mini_nap_recycling import mini_nap_temporary_owner_ids
            excluded = set() if temporary else mini_nap_temporary_owner_ids(self.brain.decoder)
            actual = tuple(sorted((paths[id(update._owner)], update._owner) for update in updates
                                  if id(update._owner) not in excluded))
            self.targets = actual if targets is None else targets
            if any((path, owner) not in actual for path, owner in self.targets):
                raise ValueError("Mini Nap clock cannot borrow foreign or temporary durable targets")
            del updates, streams
        self.groups = (groups if groups is not None else
            ({"groupId": "fast", "period": 1, "targetIndices": list(range(len(self.targets)))},) if temporary else
            _build_nap_groups(self.brain.decoder, self.targets, intervals,
                lambda value: value.owner if type(value) is MiniNativeLinear else value))

    def require(self, brain, targets):
        self.lifetime.require_parent()
        if (self.failed or brain is not self.brain or self.lifetime.checkpoint is not self.checkpoint
                or self.lifetime.cortex is not self.cortex or self.lifetime.work_directory is None):
            raise RuntimeError("Connected Mini Nap cannot reuse a failed or replaced private candidate")
        self.cortex._require()
        members = {"decoder" + ("." + path if path else ""): node for path, node in self.brain.decoder.named_modules()}
        if any(members.get(path) is not owner or owner._active_update is not None or owner._poisoned for path, owner in targets):
            raise ValueError("Connected Mini Nap lost its exact native factor owner identity")

    @contextmanager
    def capture(self, targets, loss_fn):
        self.require(self.brain, targets)
        names = {path for path, _ in targets}
        original = _all_owner_seals(self.checkpoint, self.cortex)
        prepared = None
        try:
            with torch.inference_mode(False), torch.enable_grad(), _private_activity(self.brain) as paths:
                source = _policy_source_in_eval(self.brain)
                with _qat(self) as updates:
                    census, streams, _seal = _targets(self.brain.decoder, paths, updates)
                    if census != self.census or tuple((path, role, value.numel()) for path, role, value in streams) != self.schema:
                        raise ValueError("Connected Mini Nap capture changed its typed native coordinates")
                    wanted = tuple(item for item in streams if item[0] in names)
                    schema = tuple(item for item in self.schema if item[0] in names)
                    prepared = _new_record(self, schema, names, source)
                    loss, terms = _backward(lambda: _bounded_objective(self.brain, loss_fn, self.stopped), self.stopped)
                    _record_derivatives(prepared, wanted, self.stopped)
                    del updates, streams, wanted
                if _policy_source_in_eval(self.brain) != source:
                    raise RuntimeError("Connected Mini Nap observation changed its sampled native policy")
            current = _all_owner_seals(self.checkpoint, self.cortex)
            if current.keys() != original.keys() or any(current[owner] is not seal for owner, seal in original.items()):
                raise RuntimeError("Connected Mini read-only Nap observation changed native owners")
            _, before = _sealed_selection(targets, self.stopped)
            prepared.before_selected_sha256 = prepared.after_selected_sha256 = before
            prepared._seal(loss=loss, terms=terms, applied=False)
            checksum = _record_sha256(prepared, self.stopped)
            self.captures[prepared] = (uuid.uuid4().hex, checksum, prepared._db,
                {path: (owner, original[owner]) for path, owner in targets})
            yield prepared
        finally:
            if prepared is not None:
                self.captures.pop(prepared, None)
                prepared.close()


class _FactorWindow:
    def __init__(self, domain, targets, rate):
        self.domain, self.targets, self.rate = domain, targets, rate
        domain.require(domain.brain, targets)
        self.names = {path for path, _owner in targets}
        self.baseline, self.source = _sealed_selection(targets, domain.stopped)
        self.gradient = _new_record(domain, tuple(item for item in domain.schema if item[0] in self.names), self.names, "")
        self.pending, self.terms, self.loss = set(), 0, 0.
        self.chain = sha256(b"omni-nap-issued-observation-chain-v1\0").hexdigest()
        self.preserved, self.closed, self.applied = False, False, False

    def _require(self):
        if self.closed or self.applied:
            raise RuntimeError("Connected Mini Nap gradient window is no longer writable")
        self.domain.require(self.domain.brain, self.targets)
        seals, current = _sealed_selection(self.targets, self.domain.stopped)
        if current != self.source or any(left is not right for left, right in zip(self.baseline, seals, strict=True)):
            raise ValueError("Connected Mini Nap window predates its own exact native group")

    def add(self, capture):
        self._require()
        owner = self.domain.captures.get(capture)
        if (owner is None or owner[0] in self.pending or capture.applied or capture.changed or capture._db is not owner[2]
                or _record_sha256(capture, self.domain.stopped) != owner[1]):
            raise ValueError("Connected Mini Nap window needs one unchanged actual native observation")
        for (path, projection), seal in zip(self.targets, self.baseline, strict=True):
            expected = owner[3].get(path)
            if expected is None or expected[0] is not projection or expected[1] is not seal:
                raise ValueError("Connected Mini Nap derivative belongs to a different original group")
        loss = math.fsum((self.loss, capture.loss))
        if not math.isfinite(loss):
            raise ValueError("Connected Mini Nap accumulated objective is nonfinite")
        database = self.gradient._db
        database.execute("SAVEPOINT mini_nap_observation")
        try:
            for path, stream, start, values in capture.tiles():
                if self.domain.stopped():
                    raise InterruptedError("Connected Mini Nap stopped during actual derivative accumulation")
                if path in self.names:
                    self.gradient._add(path, stream, start, values)
            self._require()
            database.execute("RELEASE mini_nap_observation")
        except BaseException:
            database.execute("ROLLBACK TO mini_nap_observation")
            database.execute("RELEASE mini_nap_observation")
            raise
        self.pending.add(owner[0])
        self.loss, self.terms = loss, self.terms + capture.terms
        self.chain = sha256((self.chain + owner[0] + owner[1]).encode("ascii")).hexdigest()
        return {"captureId": owner[0], "captureDigestSha256": owner[1], "captureSourceSha256": capture.source_sha256,
            "selectedSourceSha256": self.source, "observationCount": len(self.pending), "accumulatedSourcesSha256": self.chain}

    def apply(self):
        self._require()
        if not self.pending:
            raise ValueError("Connected Mini Nap cannot apply an empty native window")
        domain, prepared = self.domain, self.gradient
        original = _all_owner_seals(domain.checkpoint, domain.cortex)
        writable = {owner for _, owner in self.targets}
        prepared._source = policy_source_identity(domain.brain)
        prepared.before_selected_sha256 = self.source
        prepared._seal(loss=self.loss, terms=self.terms, applied=False)
        prepared.accumulated_gradient_sha256 = _record_sha256(prepared, domain.stopped)
        try:
            with torch.inference_mode(False), torch.enable_grad(), \
                    native_parameter_read_only(owner_predicate=lambda owner: owner not in writable), \
                    _qat(domain) as updates:
                _apply_window_streams(domain, self, updates)
                del updates
            current = _all_owner_seals(domain.checkpoint, domain.cortex)
            if current.keys() != original.keys() or any(current[owner] is not seal and owner not in writable
                    for owner, seal in original.items()):
                raise RuntimeError("Connected Mini Nap native group changed a protected or other period")
            after_seals, after = _sealed_selection(self.targets, domain.stopped)
            domain.lifetime.require_parent()
            prepared.after_selected_sha256 = after
            # A publication can advance its revision without changing any
            # stream (e.g. an update too small for its existing dtype).
            prepared.changed = any(old.digests != new.digests
                for old, new in zip(self.baseline, after_seals, strict=True))
            prepared.observations = len(self.pending)
            prepared.accumulated_sources_sha256 = self.chain
            prepared.applied = self.applied = self.preserved = True
            return prepared
        except BaseException:
            domain.failed = True  # A partial clone publication is never a usable candidate.
            raise

    def close(self):
        if not self.closed:
            self.gradient.close()
            if self.preserved:
                # The stock clock has already retained its actual update
                # receipt. Only this retired derivative journal is recycled.
                self.domain.recycled += 1
            self.closed = True


def _apply_window_streams(domain, window, updates):
    paths = {id(node): "decoder" + ("." + path if path else "") for path, node in domain.brain.decoder.named_modules()}
    census, streams, _seal = _targets(domain.brain.decoder, paths, updates)
    if census != domain.census or tuple((path, role, value.numel()) for path, role, value in streams) != domain.schema:
        raise ValueError("Connected Mini Nap publication changed its exact native master layout")
    wanted = {(path, role): value for path, role, value in streams if path in window.names}
    changed = set()
    with torch.no_grad():
        for path, role, offset, values in window.gradient.tiles():
            if domain.stopped():
                raise InterruptedError("Connected Mini Nap stopped before private group publication")
            target = wanted.get((path, role))
            if target is None or not 0 <= offset < offset + values.numel() <= target.numel():
                raise ValueError("Connected Mini Nap derivative cannot address another native master")
            delta = values.to(dtype=torch.float32, device="cpu")
            if not bool(torch.isfinite(delta).all()):
                raise ValueError("Connected Mini Nap derivative is not representable in its existing FP32 master")
            if bool(torch.count_nonzero(delta)):
                target.view(-1)[offset:offset + delta.numel()].add_(delta, alpha=-window.rate)
                changed.add(path)
        for update in updates:
            if paths[id(update._owner)] in changed:
                update.publish()
        if domain.stopped():
            raise InterruptedError("Connected Mini Nap stopped at its private native group boundary")


class _MiniNapClock(NapObservationClock):
    def __init__(self, lifetime, intervals, learning_rate, *, role="candidate", clock_id="candidate", targets=None, groups=None):
        self.domain = _MiniDomain(lifetime, intervals, targets=targets, groups=groups)
        super().__init__(self.domain.brain, self.domain.targets, self.domain.groups, clock_id=clock_id, role=role,
            learning_rate=learning_rate, cancelled=lifetime.stopped)

    def _source_guard(self):
        self.domain.lifetime.require_parent()

    def _require_targets(self, brain, targets):
        self.domain.require(brain, targets)

    def _window(self, targets):
        return _FactorWindow(self.domain, targets, self.learning_rate)

    def _capture(self, loss_fn):
        return self.domain.capture(self.allowed_targets, loss_fn)
