"""Actual Ultra decoder activity, separate from learned authority and KV caches.

A source frontier is owned by one generation invocation. Pure forwards fork
that frontier; only the exact result delivered to the sampling owner may adopt
it. Rebuilding attention after eviction, a cue change, learning or topology
rebinding is not another observation. No execution lease survives a yield.
"""
from __future__ import annotations

import builtins
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import gc
import hashlib
import json
import sys
import threading
import uuid
import weakref

import torch

from .expert_activation import causal_expert_sequence
from . import jsonl_span_runtime as _portable_id_runtime
from .ultra_temporal import UltraTemporalCleanupError
from .ultra_torch_cortex import (
    UltraTorchCorticalRegion, UltraCorticalCursor, CorticalLearningWave, CORTICAL_ROLES, STATE_NAMES,
)
from .working_attention_paging import PagedTensorSequence, WorkingAttentionCancelled


ACTIVITY_FIELD = "last_generation_ultra_activity"
FORMAT = "omni-ultra-native-cortical-activity"
VERSION = 4
_TRIAL = ContextVar("omni_ultra_cortical_forward_trial", default=None)
_RETAINED_PROBE = ContextVar("omni_ultra_cortical_retained_probe", default=None)
_WORKING_SOURCE_RETIREMENTS = set()
_MAX = (1 << 63) - 1
_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def has_cortical_runtime(root):
    return hasattr(root, "_ultra_native_cortical_registry")


def _regions(root):
    declared = getattr(root, "_ultra_native_cortical_registry", None)
    actual = tuple(module for module in root.modules() if type(module) is UltraTorchCorticalRegion)
    if (type(declared) is not tuple or not declared or
            {id(owner) for owner in declared} != {id(region.control_owner) for region in actual} or
            len({id(owner) for owner in declared}) != len(declared)):
        raise ValueError("Ultra decoder cortical registry differs from its exact actual regions")
    if len({_region_address(root, region) for region in actual}) != len(actual):
        raise ValueError("Ultra decoder cortical regions repeat an unqualified stable address")
    return actual


def _region_address(root, region):
    if "_ultra_native_composite_domain" not in root.__dict__: return region.owner_id
    from .ultra_connected_ownership import composite_domain
    return composite_domain(root).region_address(region)


def _domains(root):
    from .ultra_native_factory import UltraRegistryDomain
    domains = {}
    for module in root.modules():
        if hasattr(module, "_ultra_native_registry_domain"):
            domain = module._ultra_native_registry_domain
            if type(domain) is not UltraRegistryDomain:
                from .ultra_connected_ownership import UltraCompositeDomain
                if type(domain) is UltraCompositeDomain:
                    for child in domain.domains: domains[id(child)] = child
                    continue
                raise ValueError("Ultra decoder has a malformed actual execution domain")
            domains[id(domain)] = domain
    return tuple(domain for _key, domain in sorted(domains.items()))


@contextmanager
def execution_read(root, *, kind="forward"):
    with ExitStack() as stack:
        domains = _domains(root)
        receipts = tuple(stack.enter_context(domain.execution_read(kind=kind)) for domain in domains)
        yield tuple(zip(domains, receipts))


def _integer(value, name):
    if type(value) is not int or not 0 <= value <= _MAX:
        raise ValueError(name + " must be a nonnegative exact bounded integer")
    return value


def _identifier(value):
    if type(value) is not str or not value or len(value.encode("utf-8")) > 4096:
        raise ValueError("Ultra source event identity must be a nonempty bounded string")
    return value


_PORTABLE_ID_LEGACY = (sys.platform == "darwin" and sys.implementation.name == "cpython"
                      and sys.version_info[:3] == (3, 11, 9))
_PORTABLE_ID_PROFILE, _PORTABLE_ID_TRACE = _portable_id_runtime.PROFILE, _portable_id_runtime.TRACE
_portable_id_profile, _portable_id_trace = _portable_id_runtime.profile, _portable_id_runtime.trace
_PORTABLE_ID_LEN = len
_PORTABLE_IDENTIFIER, _PORTABLE_IDENTIFIER_CODE = _identifier, _identifier.__code__
_PORTABLE_IDENTIFIER_ADDRESS = id(_PORTABLE_IDENTIFIER_CODE)
_PORTABLE_IDENTIFIER_BUILTINS = tuple((name, vars(builtins)[name]) for name in ("type", "str", "len", "any", "all", "ValueError"))
_PORTABLE_BUILTIN_VARS, _PORTABLE_SYS_VARS = vars(builtins), vars(sys)
_PORTABLE_IDENTIFIER_GLOBALS = globals()


def _portable_source_ids_stock():
    if (_PORTABLE_SYS_VARS.get("monitoring") is not None or not _portable_id_runtime.configured()
            or _identifier is not _PORTABLE_IDENTIFIER
            or not _portable_id_runtime.matches(_identifier, _PORTABLE_IDENTIFIER_ADDRESS)):
        return False
    # Do not call a replaced builtin to establish that builtins are stock.
    for name, value in _PORTABLE_IDENTIFIER_BUILTINS:
        if _PORTABLE_BUILTIN_VARS.get(name) is not value or name in _PORTABLE_IDENTIFIER_GLOBALS:
            return False
    return _portable_id_profile() is None and _portable_id_trace() is None


def _check_portable_digest_prefix(prefix):
    for identity in prefix:
        # Exactly 64 lowercase ASCII hex characters are already a valid
        # nonempty <=4096-byte UTF-8 identifier. No normalization or data
        # retention; all other values take both original validators.
        if type(identity) is str and len(identity) == 64 and not identity.strip("0123456789abcdef"):
            continue
        _identifier(identity)
        if len(identity) != 64 or any(value not in "0123456789abcdef" for value in identity):
            raise ValueError("Ultra stable source prefix lost its exact original identity digest")


def _tensor_digest(value):
    digest = hashlib.sha256()
    for row in value.detach():
        for chunk in row.split(8192):
            digest.update(chunk.contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def _exact_id(proof):
    if proof is None:
        return None
    keys = ("requestId", "snapshotId", "snapshotSha256", "encodingSha256", "brainId", "turnId")
    if type(proof) is not dict or any(type(proof.get(key)) is not str or not proof[key] for key in keys):
        raise ValueError("Ultra exact-memory source lost its admitted stable proof identity")
    return "exact:" + hashlib.sha256(json.dumps({key: proof[key] for key in keys}, sort_keys=True).encode()).hexdigest()


def _descriptor(window, *, generated_length, window_start, exact_count=0, exact_proof=None,
                observations=(), internal_cycle=0):
    generated_length = _integer(generated_length, "Ultra generated source length")
    window_start = _integer(window_start, "Ultra retained source start")
    exact_count = _integer(exact_count, "Ultra exact source count")
    if (not isinstance(window, torch.Tensor) or window.dtype != torch.long or window.ndim != 2 or
            window.shape[0] < 1 or window.shape[1] < 1 or window_start >= generated_length or
            window.shape[1] != exact_count + generated_length - window_start):
        raise ValueError("Ultra source descriptor does not cover its exact native input window")
    ids = tuple(_identifier(item) for item in observations)
    if len(set(ids)) != len(ids):
        raise ValueError("Ultra observation batch repeats a source event identity")
    identity = _exact_id(exact_proof)
    if bool(exact_count) != (identity is not None):
        raise ValueError("Ultra exact-memory values and source identity disagree")
    return {"generatedLength": generated_length, "windowStart": window_start,
        "exactCount": exact_count, "exactId": identity, "observationIds": ids,
        "internalCycle": _integer(internal_cycle, "Ultra internal cycle"),
        "batch": int(window.shape[0]), "tokens": int(window.shape[1]),
        "tokenSha256": _tensor_digest(window)}


@dataclass
class _Session:
    cursor: UltraCorticalCursor
    frontier: int = 0
    exact_ids: tuple = ()
    observation_ids: tuple = ()
    internal_cycle: int = 0
    history: object = None
    # A connected forest retains each parent's actual internal thought count.
    # New shared cycles start relative to that count, not at the largest
    # parent's absolute time (which would invent thoughts in another parent).
    cycle_origin: int = 0


class _OwnedReadout:
    def __init__(self, region, value, purpose):
        self.lease = region.resources.acquire(value.numel() * value.element_size() + 256, purpose)
        self.tensor = None
        try:
            self.tensor = value.detach().clone()
        except BaseException:
            region.control_owner.retire(self.lease, size=value.numel() * value.element_size() + 256)
            self.lease = None
            raise

    def close(self):
        if self.lease is not None:
            self.lease.release()
            self.lease, self.tensor = None, None


def _keep_failed_readout_stop(operation, cleanup, owner):
    if (not isinstance(operation, (InterruptedError, WorkingAttentionCancelled, KeyboardInterrupt))
            or getattr(cleanup, "retirement_owner", None) is not owner):
        return False
    try:
        operation.readout_cleanup_error = cleanup
        operation.readout_retirement_owner = owner
        if getattr(operation, "cleanup_error", None) is None:
            operation.cleanup_error = cleanup
        if getattr(operation, "retirement_owner", None) is None:
            operation.retirement_owner = owner
    except BaseException:
        pass
    return True


class _Readouts:
    """Real historical V activity, not repeated newest-state placeholders.

    The actual host's existing retained-activity pager spills these values.
    Standalone operator fixtures use separately admitted resident copies. Both
    forms fork independently and preserve a historical read after rebasing KV.
    """
    def __init__(self, region, root):
        self.region, self.keys, self.values, self.sequence = region, {}, [], None
        self._metadata, self._retired, self.closed = None, [], False
        self.pager = root._working_pager() if callable(getattr(root, "_working_pager", None)) else None

    def append(self, key, value):
        if self.closed: raise RuntimeError("Ultra historical cortical readouts are closed")
        if key in self.keys: return self.read(key, value.device)
        size = 8192 + sum(512 + len(item.encode()) for item in self.keys) + 512 + len(key.encode())
        lease = self.region.resources.acquire(size, "Ultra cortical readout index")
        try:
            if self.pager is not None:
                part = value.detach().unsqueeze(1)
                if self.sequence is None:
                    self.sequence = self.pager.sequence(part)
                else:
                    self.sequence.append(part)
                index = self.sequence.length - 1
            else:
                owned = _OwnedReadout(self.region, value, "Ultra bounded resident cortical readout")
                self.values.append(owned)
                index = len(self.values) - 1
            self.keys[key] = index
        except BaseException as operation:
            self._retired.append((lease, None))
            try:
                self._cleanup(committed=False)
            except UltraTemporalCleanupError as cleanup:
                if not _keep_failed_readout_stop(operation, cleanup, self): raise
            raise
        if self._metadata is not None: self._retired.append((self._metadata, None))
        self._metadata = lease
        self._cleanup(committed=False)
        return value

    def read(self, key, device):
        if self.closed or key not in self.keys:
            raise ValueError("Ultra cache rebuild lost a real retained cortical readout")
        index = self.keys[key]
        if self.sequence is not None:
            return self.sequence.read(index, index + 1, torch.device(device))[:, 0]
        value = self.values[index].tensor
        if value.device != device:
            raise ValueError("Ultra resident readout moved to an unverified compute backend")
        return value

    def fork(self, root):
        result = _Readouts(self.region, root)
        try:
            size = 1024 + sum(512 + len(key.encode()) for key in self.keys)
            result._metadata = self.region.resources.acquire(size, "Ultra private cortical readout index")
            result.keys = dict(self.keys)
            if self.sequence is not None:
                result.sequence = self.sequence.fork()
            else:
                for value in self.values:
                    result.values.append(_OwnedReadout(self.region, value.tensor, "Ultra private resident cortical readout"))
            return result
        except BaseException as operation:
            try:
                result.close()
            except UltraTemporalCleanupError as cleanup:
                if not _keep_failed_readout_stop(operation, cleanup, result): raise
                # The failed fork never returned to a caller. Keep its
                # unsettled owner here even if the Stop already names a
                # different retirement owner.
                try: self._retired.append((result, None))
                except MemoryError: pass  # The error still names the child.
            raise

    def wire(self, captures):
        values = []
        try:
            for owned in self.values:
                value = owned.tensor
                size = value.numel() * value.element_size() + 256
                lease = self.region.resources.acquire(size, "Ultra resident readout portable capture")
                captures.append((self.region.control_owner, lease, size))
                values.append(value.clone())
        except BaseException:
            values.clear()
            raise
        return {"keys": dict(self.keys), "sequence": None if self.sequence is None else self.sequence.fork(),
            "resident": tuple(values)}

    @classmethod
    def restore(cls, region, root, value, batch, dtype):
        if (type(value) is not dict or set(value) != {"keys", "sequence", "resident"} or
                type(value["keys"]) is not dict or type(value["resident"]) not in (tuple, list)):
            raise ValueError("Ultra historical readout wire state has another schema")
        for key, index in value["keys"].items():
            _identifier(key); _integer(index, "Ultra readout ordinal")
        sequence = value["sequence"]
        if sequence is not None:
            if type(sequence) is not PagedTensorSequence or value["resident"] or sequence.shape != (batch, sequence.length, region.width) or sequence.dtype != dtype:
                raise ValueError("Ultra readout pages have another shape/backend/type")
            count = sequence.length
        else:
            count = len(value["resident"])
            if any(not isinstance(item, torch.Tensor) or item.shape != (batch, region.width) or item.dtype != dtype or
                    not bool(torch.isfinite(item).all()) for item in value["resident"]):
                raise ValueError("Ultra resident historical readout changed shape/type/range")
        if len(value["keys"]) != count or set(value["keys"].values()) != set(range(count)):
            raise ValueError("Ultra historical readout index has gaps or duplicate ordinal aliases")
        result = cls(region, root)
        try:
            result._metadata = region.resources.acquire(8192 + sum(512 + len(key.encode()) for key in value["keys"]),
                "Ultra restored cortical readout index")
            result.keys = dict(value["keys"])
            if sequence is not None:
                result.sequence = sequence.fork()
                result.pager = sequence.pager
            else:
                for item in value["resident"]:
                    result.values.append(_OwnedReadout(region, item, "Ultra restored resident cortical readout"))
            return result
        except BaseException:
            result.close()
            raise

    def close(self):
        if not self.closed:
            if self.sequence is not None:
                self._retired.append((self.sequence, None)); self.sequence = None
            self._retired.extend((owned, None) for owned in self.values)
            if self._metadata is not None:
                self._retired.append((self._metadata, self.keys)); self._metadata = None
            self.keys, self.values, self.closed = {}, [], True
        self._cleanup(committed=True)

    def _cleanup(self, *, committed):
        while self._retired:
            owner, payload = self._retired[0]
            try:
                owner.close() if isinstance(owner, (_OwnedReadout, _Readouts, PagedTensorSequence)) else owner.release()
            except BaseException as cause:
                error = UltraTemporalCleanupError(len(self._retired), committed=committed)
                error.retirement_owner, error.operation = self, "native-cortical-readout-retirement"
                raise error from cause
            self._retired.pop(0)


class UltraGenerationActivity:
    """Owned accepted activity; the descriptor is pending until result adoption."""
    def __init__(self, root, *, invocation_id=None, branch_id=None):
        self.root = weakref.ref(root)
        regions = _regions(root)
        self.regions = {}
        self.invocation_id = _identifier(invocation_id or "ultra:" + uuid.uuid4().hex)
        self.branch_id = None if branch_id is None else _identifier(branch_id)
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self._revision, self._origin = 0, None
        self._trial_readers = 0
        self.sessions, self.pending, self.bindings = {}, None, ()
        # Explicit source identities are installed only by the typed accepted
        # working-continuation owner. Ordinary isolated component invocations
        # retain their existing local g:ordinal identities.
        self.source_prefix, self.source_namespace = (), None
        self._retired, self._lease = [], None
        from .ultra_connected_ownership import composite_domain
        composite = composite_domain(root)
        self.resources = regions[0].resources if composite is None else composite.resources
        with self._transition("construct"), ExitStack() as reads:
            for region in sorted(regions, key=lambda value: value.owner_id):
                reads.enter_context(region.control_owner.read_scope())
                region._open()
            size = (8192 + len(self.invocation_id.encode()) + (0 if self.branch_id is None else len(self.branch_id.encode()))
                + sum(1024 + len(region.owner_id.encode()) for region in regions))
            self._lease = self.resources.acquire(size, "Ultra invocation cortical source frontier")
            self.regions = {_region_address(root, region): region for region in regions}
            for region in regions:
                region._native_activity_owners.add(self)

    @contextmanager
    def _transition(self, name):
        with self._lock:
            if self._phase is not None:
                raise RuntimeError("cannot recursively reenter an Ultra invocation activity transition")
            if self._closed:
                raise RuntimeError("Ultra invocation activity is closed")
            if self._trial_readers and name not in ("fork", "portable-capture"):
                raise RuntimeError("Ultra accepted activity is frozen by a real private forward")
            self._phase = name
            try:
                yield
            finally:
                self._phase = None

    def _metadata_bytes(self):
        pending = 0 if self.pending is None else sum(64 + len(value.encode()) for value in self.pending["observationIds"])
        base = (8192 + len(self.invocation_id.encode()) + (0 if self.branch_id is None else len(self.branch_id.encode()))
            + sum(1024 + len(key.encode()) for key in self.regions))
        source = sum(96 + len(value.encode()) for value in self.source_prefix)
        source += 0 if self.source_namespace is None else 128 + len(self.source_namespace.encode())
        return base + source + pending + sum(1024 + sum(len(value.encode("utf-8")) + 64 for value in
            (*session.exact_ids, *session.observation_ids)) for session in self.sessions.values())

    def _rebind(self, receipts):
        root = self.root()
        if root is None or {_region_address(root, region): region for region in _regions(root)} != self.regions:
            raise RuntimeError("Ultra invocation cortical topology changed beyond a safe activity rebase")
        # The enclosing fresh real read lease authenticates this rebase. It
        # changes only a derived topology receipt, never source/cortical time.
        self.bindings = tuple((domain, receipt.binding) for domain, receipt in receipts)

    def prepare(self, window, *, generated_length, window_start, exact_count=0, exact_proof=None, observations=()):
        with self._transition("prepare-source"):
            cycle = (max((session.internal_cycle - session.cycle_origin for session in self.sessions.values()), default=0)
                if self.pending is None else self.pending["internalCycle"])
            unfinished = (() if self.pending is None else tuple(identity for identity in self.pending["observationIds"]
                if any(key not in self.sessions or identity not in self.sessions[key].observation_ids for key in self.regions)))
            ids = tuple(dict.fromkeys((*unfinished, *observations)))
            size = self._metadata_bytes() + 8192 + sum(64 + len(_identifier(value).encode()) for value in ids)
            lease = self.resources.acquire(size, "Ultra pending source descriptor")
            try:
                candidate = _descriptor(window, generated_length=generated_length, window_start=window_start,
                    exact_count=exact_count, exact_proof=exact_proof, observations=ids, internal_cycle=cycle)
            except BaseException:
                self._retired.append((lease, None))
                self._cleanup(committed=False)
                raise
            old = self._lease
            self.pending, self._lease = candidate, lease
            self._retired.append((old, None))
            self._cleanup(committed=True)

    def internal_cycle(self):
        with self._transition("internal-cycle"):
            if self.pending is None:
                raise RuntimeError("Ultra internal thinking has no admitted source frontier")
            value = dict(self.pending)
            value["internalCycle"] = _integer(value["internalCycle"] + 1, "Ultra internal cycle")
            self.pending = value

    def fork(self):
        root = self.root()
        if root is None:
            raise RuntimeError("Ultra invocation lost its actual decoder owner")
        with execution_read(root, kind="probe") as receipts, self._transition("fork"):
            if {_region_address(root, region): region for region in _regions(root)} != self.regions:
                raise RuntimeError("Ultra activity fork lost its original cortical topology")
            bindings = tuple((domain, receipt.binding) for domain, receipt in receipts)
            result = UltraGenerationActivity(root, invocation_id=self.invocation_id, branch_id=self.branch_id)
            try:
                # A replacement metadata lease is admitted before copying an
                # event ledger. Cursor copies have their own actual quotas.
                extra = self.resources.acquire(self._metadata_bytes(), "Ultra private invocation event ledger")
                result._retired.append((result._lease, None))
                result._lease = extra
                result.pending = None if self.pending is None else dict(self.pending)
                result.source_prefix, result.source_namespace = self.source_prefix, self.source_namespace
                # Forking only publishes the child's fresh derived binding;
                # it cannot edit the accepted parent's source frontier.
                result.bindings = bindings
                for key, session in self.sessions.items():
                    copied = _Session(session.cursor.fork(), session.frontier,
                        session.exact_ids, session.observation_ids, session.internal_cycle,
                        cycle_origin=session.cycle_origin)
                    result.sessions[key] = copied
                    copied.history = session.history.fork(root)
                result._origin = weakref.ref(self), self._revision
                result._cleanup(committed=False)
                return result
            except BaseException:
                result.close()
                raise

    def _cleanup(self, *, committed):
        while self._retired:
            owner, payload = self._retired[0]
            try:
                owner.close() if isinstance(owner, (UltraCorticalCursor, _Readouts)) else owner.release()
            except BaseException as cause:
                error = UltraTemporalCleanupError(len(self._retired), committed=committed)
                error.retirement_owner, error.operation = self, "native-cortical-invocation-retirement"
                raise error from cause
            self._retired.pop(0)

    def adopt(self, candidate):
        if type(candidate) is not UltraGenerationActivity or candidate is self:
            raise ValueError("Ultra source adoption needs an actual distinct private activity fork")
        with ExitStack() as guards:
            for owner in sorted((self, candidate), key=id):
                guards.enter_context(owner._transition("selected-result-adoption"))
            origin = candidate._origin
            if (origin is None or origin[0]() is not self or origin[1] != self._revision or
                    candidate.invocation_id != self.invocation_id or candidate.regions != self.regions or
                    candidate.branch_id != self.branch_id or candidate._retired):
                raise ValueError("Ultra selected activity fork is stale, foreign or awaiting cleanup")
            old_sessions, old_lease = self.sessions, self._lease
            self.sessions, self.pending, self.bindings, self._lease = (
                candidate.sessions, candidate.pending, candidate.bindings, candidate._lease)
            self.source_prefix, self.source_namespace = candidate.source_prefix, candidate.source_namespace
            self._revision = _integer(self._revision + 1, "Ultra invocation revision")
            candidate.sessions, candidate._lease, candidate._closed = {}, None, True
            self._retired.extend((session.cursor, None) for session in old_sessions.values())
            self._retired.extend((session.history, None) for session in old_sessions.values())
            self._retired.append((old_lease, old_sessions))
            self._cleanup(committed=True)

    def portable(self, *, _proof_only=False):
        if type(_proof_only) is not bool:
            raise TypeError("Ultra portable proof selection must be explicit Boolean metadata")
        root = self.root()
        if root is None:
            raise RuntimeError("Ultra invocation lost its native checkpoint owner")
        captures, sessions = [], {}
        with execution_read(root, kind="snapshot") as receipts, self._transition("portable-capture"):
            if _proof_only:
                # A wave checksum must not publish even a derived source
                # receipt. Validate the identical regional closure while
                # leaving this live invocation's binding tuple untouched.
                if {_region_address(root, region): region for region in _regions(root)} != self.regions:
                    raise RuntimeError("Ultra proof capture lost its original cortical topology")
            else:
                self._rebind(receipts)
            try:
                from .ultra_execution_compatibility import capture_ultra_execution_compatibility
                device = next(iter(self.sessions.values())).cursor.device if self.sessions else "cpu"
                implementation = capture_ultra_execution_compatibility(root, device)["sha256"]
                for key, session in self.sessions.items():
                    cursor = session.cursor
                    with cursor._transition("native-portable-capture"), cursor.region.control_owner.read_scope():
                        size = cursor.required_bytes(cursor.region.width, cursor.batch_size, cursor.dtype) + 8192
                        lease = cursor.region.resources.acquire(size, "Ultra exact native cursor tensor capture")
                        captures.append((cursor.region.control_owner, lease, size))
                        sessions[key] = {"frontier": session.frontier, "exactIds": session.exact_ids,
                            "observationIds": session.observation_ids, "internalCycle": session.internal_cycle,
                            "cursorInvocationId": cursor.invocation_id, "cycleOrigin": session.cycle_origin,
                            "width": cursor.region.width, "batch": cursor.batch_size,
                            "dtype": str(cursor.dtype).removeprefix("torch."), "nextIndex": cursor.next_index,
                            "steps": cursor.steps, "history": session.history.wire(captures),
                            "states": {role: {name: value.detach().clone() for name, value in state.items()}
                                for role, state in cursor.states.items()},
                            "spikes": {role: value.clone() for role, value in cursor.spikes.items()},
                            "counts": {role: value.clone() for role, value in cursor.counts.items()},
                            "receipt": None if cursor._receipt is None else {"index": cursor._receipt[0],
                                "sha256": cursor._receipt[1], "output": cursor._receipt[2].detach().clone()}}
                        from .ultra_torch_coordination import capture_schedule
                        sessions[key]["coordination"] = capture_schedule(cursor, captures)
                return UltraGenerationActivityState({"format": FORMAT, "version": VERSION,
                    "invocationId": self.invocation_id, "branchId": self.branch_id,
                    "sourcePrefix": self.source_prefix, "sourceNamespace": self.source_namespace,
                    "regionIds": tuple(self.regions), "pending": self.pending, "sessions": sessions,
                    "implementationSha256": implementation}, captures)
            except BaseException:
                for value in sessions.values():
                    sequence = value.get("history", {}).get("sequence")
                    if sequence is not None: sequence.close()
                sessions.clear()
                for controls, lease, size in captures:
                    controls.retire(lease, size=size)
                raise

    def close(self):
        with self._lock:
            if not self._closed:
                with self._transition("close"):
                    self._retired.extend((session.cursor, None) for session in self.sessions.values())
                    self._retired.extend((session.history, None) for session in self.sessions.values() if session.history is not None)
                    if self._lease is not None:
                        self._retired.append((self._lease, self.sessions))
                    self.sessions, self.pending, self._lease, self._closed = {}, None, None, True
            self._cleanup(committed=True)
            for region in self.regions.values():
                region._native_activity_owners.discard(self)

    def retry_cleanup(self):
        with self._lock:
            if self._phase is not None:
                raise RuntimeError("cannot recursively clean an Ultra invocation transition")
            self._phase = "retry-cleanup"
            try: self._cleanup(committed=True)
            finally: self._phase = None

    def __del__(self):
        if not getattr(self, "_closed", True) or getattr(self, "_retired", ()):
            try: self.close()
            except BaseException:
                # A failed finalizer must not orphan an admitted event ledger
                # or readout whose owner object is otherwise unreachable.
                regions = getattr(self, "regions", {})
                if regions and not getattr(self, "_orphan_retained", False):
                    self._orphan_retained = True
                    controls = next(iter(regions.values())).control_owner
                    with controls._lock:
                        controls._queue(_ActivityRetirement(self), self)


class _ActivityRetirement:
    def __init__(self, owner): self.owner = owner
    def release(self):
        if self.owner is not None:
            self.owner.retry_cleanup()
            self.owner = None


class UltraGenerationActivityState:
    """Closed activity-only wire state. It cannot execute until verified bind."""
    def __init__(self, state, captures=()):
        if (type(state) is not dict or set(state) != {"format", "version", "invocationId", "branchId", "sourcePrefix", "sourceNamespace", "regionIds", "pending", "sessions", "implementationSha256"} or
                state["format"] != FORMAT or type(state["version"]) is not int or state["version"] != VERSION or
                type(state["regionIds"]) not in (tuple, list) or type(state["sessions"]) is not dict or
                set(state["sessions"]) - set(state["regionIds"])):
            raise ValueError("unknown or incomplete Ultra invocation activity wire schema")
        _identifier(state["invocationId"])
        offered = state["sourcePrefix"]
        if type(offered) not in (tuple, list):
            raise ValueError("Ultra stable source prefix must be a closed ordered sequence")
        # The typed envelope remains visible to its owner's writer/reader,
        # but adopting it must use the exact IDs that passed validation.
        # A tuple is reused; only a mutable list needs a shallow snapshot.
        prefix = tuple(offered)
        if (_PORTABLE_ID_LEGACY and sys.getprofile is _PORTABLE_ID_PROFILE and sys.gettrace is _PORTABLE_ID_TRACE
                and _portable_id_profile() is None and _portable_id_trace() is None
                and not gc.callbacks and _PORTABLE_ID_LEN(prefix) >= 128 and _portable_source_ids_stock()):
            _check_portable_digest_prefix(prefix)
        else:
            for identity in prefix:
                _identifier(identity)
                if len(identity) != 64 or any(value not in "0123456789abcdef" for value in identity):
                    raise ValueError("Ultra stable source prefix lost its exact original identity digest")
        namespace = state["sourceNamespace"]
        if namespace is not None: _identifier(namespace)
        if bool(prefix) != (namespace is not None):
            raise ValueError("Ultra stable source prefix lost its owned turn namespace")
        if state["branchId"] is not None: _identifier(state["branchId"])
        if len(set(state["regionIds"])) != len(state["regionIds"]):
            raise ValueError("Ultra activity repeats a region identity")
        for key in state["regionIds"]: _identifier(key)
        if (type(state["implementationSha256"]) is not str or len(state["implementationSha256"]) != 64 or
                any(value not in "0123456789abcdef" for value in state["implementationSha256"])):
            raise ValueError("Ultra portable activity lost its exact implementation seal")
        self.state, self._captures = state, list(captures)
        self._shared = {"references": 1, "state": state, "captures": self._captures, "source": (prefix, namespace)}

    def _verified_source(self, state):
        error = "Ultra portable source identities changed before verified restore"
        if self.state is not state or self._shared["state"] is not state:
            raise ValueError(error)
        prefix, namespace = self._shared["source"]
        current, current_namespace = state.get("sourcePrefix"), state.get("sourceNamespace")
        if ("sourceNamespace" not in state or current_namespace is not namespace
                and (type(current_namespace) is not str or type(namespace) is not str or current_namespace != namespace)):
            raise ValueError(error)
        if current is not prefix:
            if type(current) not in (tuple, list) or len(current) != len(prefix):
                raise ValueError(error)
            current = tuple(current)
            if any(type(identity) is not str for identity in current) or current != prefix:
                raise ValueError(error)
        return prefix, namespace

    def fork(self):
        # Unbound decoded values are immutable inputs to verified binding.
        # Binding always makes independent admitted cursor copies.
        if self.state is None:
            raise RuntimeError("Ultra portable activity was closed")
        result = object.__new__(UltraGenerationActivityState)
        self._shared["references"] += 1
        result.state, result._captures, result._shared = self.state, self._captures, self._shared
        return result

    def bind_verified(self, root):
        state = self.state
        if state is None:
            raise RuntimeError("Ultra portable activity was closed")
        source_prefix, source_namespace = self._verified_source(state)
        with execution_read(root, kind="prefill") as receipts:
            from .ultra_execution_compatibility import require_ultra_execution_compatibility
            device = (next(iter(state["sessions"].values()))["states"]["I"]["activity"].device
                if state["sessions"] else "cpu")
            require_ultra_execution_compatibility(state["implementationSha256"], root, device)
            result = UltraGenerationActivity(root, invocation_id=state["invocationId"], branch_id=state["branchId"])
            try:
                with result._transition("verified-activity-restore"):
                    if tuple(result.regions) != tuple(state["regionIds"]):
                        raise ValueError("verified native checkpoint has another cortical region topology")
                    for key, value in state["sessions"].items():
                        region = result.regions[key]
                        cycle = _integer(value["internalCycle"], "restored internal cycle")
                        origin = _integer(value["cycleOrigin"], "restored original internal-cycle baseline")
                        if origin > cycle:
                            raise ValueError("Ultra original thought baseline exceeds actual admitted cortical time")
                        cursor = _restore_tensor_cursor(region, _identifier(value["cursorInvocationId"]), value)
                        session = _Session(cursor, _integer(value["frontier"], "restored source frontier"),
                            _ids(value["exactIds"]), _ids(value["observationIds"]),
                            cycle, cycle_origin=origin)
                        result.sessions[key] = session
                        session.history = _Readouts.restore(region, root, value["history"], cursor.batch_size, cursor.dtype)
                        generated = sorted(int(label[2:]) for label in session.history.keys if label.startswith("g:") and label[2:].isdigit())
                        if ((source_namespace is None and
                                (len(generated) != session.frontier or any(index != ordinal for ordinal, index in enumerate(generated)))) or
                                cursor.next_index != len(session.history.keys) + len(session.observation_ids) + session.internal_cycle or
                                any(count != cursor.next_index for count in cursor.steps)):
                            raise ValueError("Ultra restored source/event histories disagree with the real cortical frontier")
                    self._verified_source(state)
                    result.source_prefix = source_prefix
                    result.source_namespace = source_namespace
                    result.pending = _validate_pending(state["pending"])
                    if result.source_namespace is not None and result.pending is not None and any(
                            session.frontier > result.pending["generatedLength"] for session in result.sessions.values()):
                        raise ValueError("Ultra restored working frontier exceeds its exact current source window")
                    result._rebind(receipts)
                    lease = result.resources.acquire(result._metadata_bytes(), "Ultra restored invocation event ledger")
                    result._retired.append((result._lease, None))
                    result._lease = lease
                    result._cleanup(committed=False)
                    self._verified_source(state)
                    return result
            except BaseException:
                result.close()
                raise

    def close(self):
        if self.state is not None:
            self.state = None
            self._shared["references"] -= 1
        if self._shared["references"]:
            return
        if self._shared["state"] is None: return
        failure = None
        while self._captures:
            controls, lease, size = self._captures.pop()
            try: controls.retire(lease, size=size)
            except BaseException as error: failure = failure or error
        if self._shared["state"] is not None:
            for value in self._shared["state"]["sessions"].values():
                sequence = value.get("history", {}).get("sequence")
                if sequence is not None:
                    try:
                        sequence.close()
                        value["history"]["sequence"] = None
                    except BaseException as error: failure = failure or error
        if failure is None:
            self._shared["state"] = self._shared["source"] = None
        if failure is not None: raise failure

    def __del__(self):
        try: self.close()
        except BaseException: pass


def _ids(value):
    if type(value) not in (tuple, list):
        raise ValueError("Ultra source event ledger must be an exact sequence")
    result = tuple(_identifier(item) for item in value)
    if len(set(result)) != len(result):
        raise ValueError("Ultra source event ledger contains duplicate identities")
    return result


def _validate_pending(value):
    if value is None: return None
    if (type(value) is not dict or set(value) != {"generatedLength", "windowStart", "exactCount", "exactId",
            "observationIds", "internalCycle", "batch", "tokens", "tokenSha256"}):
        raise ValueError("Ultra pending source descriptor has an unknown schema")
    for key in ("generatedLength", "windowStart", "exactCount", "internalCycle", "batch", "tokens"):
        _integer(value[key], "Ultra pending " + key)
    if (not 0 <= value["windowStart"] < value["generatedLength"] or value["batch"] < 1 or
            value["tokens"] != value["exactCount"] + value["generatedLength"] - value["windowStart"] or
            type(value["tokenSha256"]) is not str or len(value["tokenSha256"]) != 64 or
            any(letter not in "0123456789abcdef" for letter in value["tokenSha256"]) or
            bool(value["exactCount"]) != (value["exactId"] is not None)):
        raise ValueError("Ultra pending source geometry/hash is invalid")
    if value["exactId"] is not None: _identifier(value["exactId"])
    result = dict(value)
    result["observationIds"] = _ids(value["observationIds"])
    return result


def _restore_tensor_cursor(region, invocation_id, value):
    fields = {"frontier", "exactIds", "observationIds", "internalCycle", "width", "batch", "dtype",
        "nextIndex", "steps", "states", "spikes", "counts", "receipt", "history", "coordination",
        "cursorInvocationId", "cycleOrigin"}
    if (type(value) is not dict or set(value) != fields or value["width"] != region.width or
            type(value["width"]) is not int or value["dtype"] not in _DTYPES):
        raise ValueError("Ultra restored cursor has another geometry or schema")
    batch = _integer(value["batch"], "Ultra restored batch")
    next_index = _integer(value["nextIndex"], "Ultra restored cortical index")
    if batch < 1 or type(value["steps"]) not in (tuple, list) or len(value["steps"]) != batch:
        raise ValueError("Ultra restored cursor lost its per-example counters")
    steps = tuple(_integer(item, "Ultra restored example step") for item in value["steps"])
    if any(step > next_index for step in steps):
        raise ValueError("Ultra restored example step exceeds its cortical frontier")
    dtype, device = _DTYPES[value["dtype"]], None
    def tensor(item, kind, nonnegative=False):
        nonlocal device
        if (not isinstance(item, torch.Tensor) or item.shape != (batch, region.width) or item.dtype != kind or
                not bool(torch.isfinite(item).all()) or nonnegative and bool((item < 0).any())):
            raise ValueError("Ultra restored cortical activity tensor changed shape/type/range")
        if device is None: device = item.device
        if item.device != device:
            raise ValueError("Ultra restored cursor splits its exact compute backend")
    for field in ("states", "spikes", "counts"):
        if type(value[field]) is not dict or set(value[field]) != set(CORTICAL_ROLES):
            raise ValueError("Ultra restored activity lost its six-role closure")
    for role in CORTICAL_ROLES:
        if type(value["states"][role]) is not dict or set(value["states"][role]) != set(STATE_NAMES):
            raise ValueError("Ultra restored activity lost a real neuron-state family")
        for item in value["states"][role].values(): tensor(item, dtype)
        tensor(value["spikes"][role], torch.int64, True)
        tensor(value["counts"][role], torch.int64, True)
        if bool((value["spikes"][role] > value["counts"][role]).any()):
            raise ValueError("Ultra restored last spikes exceed retained event counts")
    receipt = value["receipt"]
    if receipt is None:
        if next_index: raise ValueError("Ultra restored advanced cursor lost its exact latest receipt")
    else:
        if (type(receipt) is not dict or set(receipt) != {"index", "sha256", "output"} or
                type(receipt["index"]) is not int or receipt["index"] != next_index - 1 or
                type(receipt["sha256"]) is not str or len(receipt["sha256"]) != 64 or
                any(item not in "0123456789abcdef" for item in receipt["sha256"])):
            raise ValueError("Ultra restored cursor lost its exact receipt/frontier binding")
        tensor(receipt["output"], dtype)
        if not torch.equal(receipt["output"], value["states"]["V"]["activity"]):
            raise ValueError("Ultra restored output receipt is not its actual last V activity")
    if next_index == 0 and any(bool(item.any()) for field in ("spikes", "counts") for item in value[field].values()):
        raise ValueError("Ultra initial cursor cannot contain historical spike events")
    cursor = region.new_cursor(invocation_id, batch, dtype=dtype, device=device)
    try:
        cursor.states = {role: {name: item.detach().clone() for name, item in families.items()}
            for role, families in value["states"].items()}
        cursor.spikes = {role: item.clone() for role, item in value["spikes"].items()}
        cursor.counts = {role: item.clone() for role, item in value["counts"].items()}
        cursor.next_index, cursor.steps = next_index, steps
        cursor._receipt = None if receipt is None else (receipt["index"], receipt["sha256"], receipt["output"].detach().clone())
        from .ultra_torch_coordination import restore_schedule
        cursor._coordination = restore_schedule(cursor, value["coordination"])
        return cursor
    except BaseException:
        cursor.close()
        raise


def invocation_activity(root, *, create=True, branch_id=None):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    if frame is None:
        return None
    state = frame.state_for(root)
    value = state.get(ACTIVITY_FIELD)
    if value is None and create:
        selected_branch = branch_id or getattr(frame, "ultra_best_pick_branch_id", None)
        source = getattr(frame, "ultra_working_source", None)
        if source is not None:
            from .ultra_working_continuation import UltraWorkingSource
            if type(source) is not UltraWorkingSource:
                raise TypeError("Ultra invocation lost its exact accepted working-source owner")
            value = source.fork_activity(root, branch_id=selected_branch)
        else:
            value = UltraGenerationActivity(root, branch_id=selected_branch)
        state[ACTIVITY_FIELD] = value
    if value is not None and type(value) is not UltraGenerationActivity:
        raise ValueError("Ultra invocation activity must be bound to its verified native checkpoint before execution")
    return value


class UltraForwardTrial:
    def __init__(self, root, activity, window):
        self.root, self.activity, self.window = root, activity, window
        self.candidate, self._working_pin = None, None
        self.committed, self.closed = False, False
        self._phase = None
        try:
            from .ultra_best_work_source import retain_working_trial_source
            self._working_pin = retain_working_trial_source(root, activity)
            self.candidate = activity.fork()
            from .ultra_native_runtime import ultra_generation_signature
            self.learned_signature = ultra_generation_signature(root)
            self.receipt = self.candidate.pending
            if (self.receipt is None or self.receipt["batch"] != window.shape[0] or
                    self.receipt["tokens"] != window.shape[1] or self.receipt["tokenSha256"] != _tensor_digest(window)):
                raise ValueError("Ultra private forward differs from its exact pending source window")
            extra = sum(1024 + sum(64 + len(value.encode()) for value in
                (*self.receipt["observationIds"], *((self.receipt["exactId"],) if self.receipt["exactId"] is not None else ())))
                for _region in self.candidate.regions)
            with self.candidate._transition("candidate-ledger-admission"):
                lease = self.candidate.resources.acquire(self.candidate._metadata_bytes() + extra,
                    "Ultra pending source event ledger")
                self.candidate._retired.append((self.candidate._lease, None))
                self.candidate._lease = lease
                self.candidate._cleanup(committed=False)
        except BaseException as operation:
            # A constructor failure has no eventual caller-owned trial. Close
            # the already-forked candidate even while the error holds us live.
            try:
                self.close()
            except BaseException as cleanup:
                if (isinstance(operation, (InterruptedError, WorkingAttentionCancelled))
                        and getattr(cleanup, "retirement_owner", None) is self.candidate):
                    operation.cleanup_error = cleanup
                    operation.cleanup_retirement_owner = self.candidate
                    if getattr(operation, "retirement_owner", None) is None:
                        operation.retirement_owner = self.candidate
                    raise operation from cleanup
                cleanup.operation_error = operation
                raise
            raise

    def apply(self, decoder, hidden, feedback, *, position):
        if self._phase is not None or self.closed:
            raise RuntimeError("cannot recursively reenter a private Ultra cortical forward")
        self._phase = "forward"
        try:
            with self.candidate._transition("private-cortical-forward"):
                return self._apply(decoder, hidden, feedback, position=position)
        finally:
            self._phase = None

    def _apply(self, decoder, hidden, feedback, *, position):
        region = getattr(decoder, "_ultra_cortical_region", None)
        address = _region_address(self.root, region) if type(region) is UltraTorchCorticalRegion else None
        if type(region) is not UltraTorchCorticalRegion or self.candidate.regions.get(address) is not region:
            raise ValueError("Ultra forward attempted a foreign cortical region")
        if hidden.ndim != 3 or hidden.shape[0] != self.receipt["batch"] or hidden.shape[2] != region.width:
            raise ValueError("Ultra cortical decoder activity has another geometry")
        session = self.candidate.sessions.get(address)
        if session is None:
            if self.receipt["windowStart"]:
                raise ValueError("Ultra cannot invent cortical history for an already-evicted source prefix")
            session = _Session(region.new_cursor(self.candidate.invocation_id, hidden.shape[0],
                dtype=hidden.dtype, device=hidden.device))
            self.candidate.sessions[address] = session
            session.history = _Readouts(region, self.root)
        if session.frontier < self.receipt["windowStart"] or session.frontier > self.receipt["generatedLength"]:
            raise ValueError("Ultra source cursor has a gap or a different generated frontier")
        if feedback is None: feedback = torch.zeros_like(hidden)
        if feedback.shape != hidden.shape:
            raise ValueError("Ultra cortical feedback must be real aligned workspace/memory activity")
        scope = (region.best_pick_scope(session.cursor.invocation_id, self.candidate.branch_id)
            if self.candidate.branch_id is not None and region.best_pick_enabled else nullcontext(None))
        with scope as best_pick:
            outputs = []
            for local in range(hidden.shape[1]):
                index = position + local
                if not 0 <= index < self.receipt["tokens"]:
                    raise ValueError("Ultra streamed cortical block exceeds the exact pending source window")
                exact = index < self.receipt["exactCount"]
                absolute = self.receipt["windowStart"] + index - self.receipt["exactCount"]
                if exact:
                    key = "e:" + self.receipt["exactId"] + ":" + str(index)
                elif self.candidate.source_namespace is not None:
                    from .ultra_working_continuation import source_token_id
                    prefix = self.candidate.source_prefix
                    identity = (prefix[absolute] if absolute < len(prefix) else source_token_id(
                        self.candidate.source_namespace, "output", absolute - len(prefix), int(self.window[0, index])))
                    key = "s:" + identity
                else:
                    key = "g:" + str(absolute)
                admit = key not in session.history.keys
                if admit:
                    self._step(region, session, hidden[:, local], feedback[:, local], best_pick)
                    session.history.append(key, session.cursor._receipt[2])
                if not exact: session.frontier = absolute + 1
                if exact and index + 1 == self.receipt["exactCount"] and self.receipt["exactId"] not in session.exact_ids:
                    session.exact_ids += (self.receipt["exactId"],)
                if index + 1 == self.receipt["tokens"]:
                    for identity in self.receipt["observationIds"]:
                        if identity not in session.observation_ids:
                            self._step(region, session, hidden[:, local], feedback[:, local], best_pick)
                            session.observation_ids += (identity,)
                    cycle = session.cycle_origin + self.receipt["internalCycle"]
                    if cycle < session.internal_cycle:
                        raise ValueError("Ultra internal-cycle receipt moved backwards")
                    while session.internal_cycle < cycle:
                        self._step(region, session, hidden[:, local], feedback[:, local], best_pick)
                        session.internal_cycle += 1
                    outputs.append(session.cursor._receipt[2])
                else:
                    outputs.append(session.history.read(key, hidden.device))
        if session.cursor._receipt is None:
            raise RuntimeError("Ultra cortical generation has no real admitted state")
        return torch.stack(outputs, dim=1)

    @staticmethod
    def _step(region, session, hidden, feedback, best_pick):
        result = region.step(session.cursor, hidden, feedback=feedback,
            token_index=session.cursor.next_index, best_pick=best_pick,
            branch_inputs=(hidden, feedback) if best_pick is not None else None)
        result.close()

    def attach(self, neural_state, cache):
        if not isinstance(neural_state, torch.Tensor):
            raise ValueError("Ultra selected result transport needs its actual neural activity tensor")
        neural_state._ultra_cortical_trial = self
        if cache is not None:
            cache._ultra_cortical_activity = self.activity

    def commit(self):
        if self.committed:
            self._retire_working_source()
            return
        if self.closed: raise RuntimeError("Ultra result activity was discarded before owner adoption")
        if self._phase is not None:
            raise RuntimeError("cannot recursively adopt an in-flight Ultra result")
        from .ultra_native_runtime import ultra_generation_signature
        self._phase = "adopting"
        try:
            with execution_read(self.root, kind="prefill"):
                if self._working_pin is not None: self._working_pin.require()
                if ultra_generation_signature(self.root) != self.learned_signature:
                    raise RuntimeError("Ultra learned authority changed before selected result adoption")
                if any(key not in self.candidate.sessions or
                        self.candidate.sessions[key].frontier != self.receipt["generatedLength"]
                        for key in self.candidate.regions):
                    raise RuntimeError("Ultra selected result omitted a cortical region/source frontier")
                try:
                    self.activity.adopt(self.candidate)
                except UltraTemporalCleanupError as error:
                    if error.committed:
                        self.committed, self.closed = True, True
                    raise
                self.committed, self.closed = True, True
        finally:
            self._phase = None
            if self.committed: self._retire_working_source()

    def _retire_working_source(self):
        if self._working_pin is not None:
            try:
                self._working_pin.close()
                self._working_pin = None
            except BaseException as error:
                _WORKING_SOURCE_RETIREMENTS.add(self)
                if getattr(error, "retirement_owner", None) is None: error.retirement_owner = self
                raise
        _WORKING_SOURCE_RETIREMENTS.discard(self)

    def close(self):
        if getattr(self, "_phase", None) is not None:
            raise RuntimeError("cannot recursively discard an in-flight Ultra result")
        self.closed = True
        try:
            if self.candidate is not None and not self.committed:
                self.candidate.close()
            self._retire_working_source()
        except BaseException:
            if self._working_pin is not None: _WORKING_SOURCE_RETIREMENTS.add(self)
            raise

    def __del__(self):
        try: self.close()
        except BaseException: pass


@contextmanager
def generation_trial(root, window, cache=None):
    existing = _TRIAL.get()
    if existing is not None:
        if root not in existing.root.modules():
            raise ValueError("nested Ultra forward crossed invocation root owners")
        yield existing
        return
    activity = invocation_activity(root)
    direct = activity is None
    if direct:
        activity = getattr(cache, "_ultra_cortical_activity", None)
        if activity is None: activity = UltraGenerationActivity(root)
        if type(activity) is not UltraGenerationActivity:
            raise ValueError("Ultra direct cache lost its exact cortical activity owner")
        activity.prepare(window, generated_length=int(window.shape[1]), window_start=0)
    with execution_read(root, kind="prefill") as receipts:
        activity._rebind(receipts)
        with activity._lock:
            if activity._phase is not None or activity._closed:
                raise RuntimeError("Ultra accepted activity is unavailable during private forward admission")
            activity._trial_readers += 1
        trial, token = None, None
        try:
            trial = UltraForwardTrial(root, activity, window)
            token = _TRIAL.set(trial)
            yield trial
        except BaseException:
            if trial is not None: trial.close()
            raise
        finally:
            if token is not None: _TRIAL.reset(token)
            with activity._lock:
                activity._trial_readers -= 1
        if direct: trial.commit()


def commit_generation_result(neural_state):
    trial = getattr(neural_state, "_ultra_cortical_trial", None)
    if type(trial) is not UltraForwardTrial:
        raise RuntimeError("Ultra genuine sampling boundary lost its exact selected cortical result")
    trial.commit()


def causal_experts(decoder, hidden, *, attention_mask=None, previous_sum=None, previous_count=0):
    """Existing overlapping experts, with a genuinely causal route per token."""
    return causal_expert_sequence(decoder, hidden, attention_mask=attention_mask,
        previous_sum=previous_sum, previous_count=previous_count)


@contextmanager
def retained_probe_observer(observer):
    """Trusted read-only retention capture, never a generation adoption scope."""
    from .ultra_native_refinement import UltraRetainedProbeObserver
    if type(observer) is not UltraRetainedProbeObserver or _RETAINED_PROBE.get() is not None:
        raise TypeError("retained cortical capture requires one exact owned observer")
    token = _RETAINED_PROBE.set(observer)
    try: yield observer
    finally: _RETAINED_PROBE.reset(token)


def cortical_training_sequence(region, hidden, learning, *, attention_mask=None, feedback=None):
    """Actual sequence/wave ownership, with branches only for enabled Best Pick."""
    if learning is not None:
        if type(learning) is not CorticalLearningWave or learning.region is not region:
            raise ValueError("cortical training sequence needs its actual same-region learning wave")
        learning.check()
    enabled = False
    if learning is not None and region.best_pick_enabled:
        coordinator = learning._joined_coordinator
        if coordinator is None:
            enabled = True  # Genuine standalone component wave + explicit region capability.
        else:
            from .ultra_native_cortical_learning import UltraNativeLearningStep
            if type(coordinator) is not UltraNativeLearningStep:
                raise ValueError("Best Pick learning has another cortical coordinator")
            enabled = coordinator.best_pick_for(region, learning)
    if not enabled:
        return region.sequence(hidden, attention_mask=attention_mask, feedback=feedback, learning=learning)
    # sequence() retains its existing private cursor creation, rollback and
    # result/tape custody. Bind the real region scope to THAT exact invocation.
    invocation = "sequence:" + str(id(hidden))
    branch_feedback = hidden.new_zeros(()).expand_as(hidden) if feedback is None else feedback
    with region.best_pick_scope(invocation, "learning:" + str(id(learning))) as scope:
        return region.sequence(hidden, attention_mask=attention_mask, feedback=feedback,
            best_pick=scope, branch_inputs=(hidden, branch_feedback), learning=learning)


def cortical_hidden(decoder, hidden, *, attention_mask=None, feedback=None, position=0):
    region = getattr(decoder, "_ultra_cortical_region", None)
    if type(region) is not UltraTorchCorticalRegion:
        raise ValueError("Ultra decoder is missing its actual six-role cortical region")
    observer = _RETAINED_PROBE.get()
    if observer is not None:
        # Observe the real post-workspace/blocks/expert vectors before either
        # genuine generation trials or independent sequence execution. The
        # observer owns bounded clones and disposable cursors, not this frame.
        observer.observe(decoder, region, hidden, attention_mask, feedback, position)
    trial = _TRIAL.get()
    if trial is not None:
        return trial.apply(decoder, hidden, feedback, position=position)
    from .ultra_native_cortical_learning import current_cortical_learning
    learning = current_cortical_learning(region) if torch.is_grad_enabled() and decoder.training else None
    if torch.is_grad_enabled() and decoder.training and learning is None:
        raise RuntimeError("Ultra cortical training requires its complete all-model native learning transaction")
    result = cortical_training_sequence(region, hidden, learning, attention_mask=attention_mask, feedback=feedback)
    # Autograd owns the exact tape reservation. Cursor lifetime is final
    # activity, not another learned model, and the wave retains rollback state.
    output = result.output
    output._ultra_cortical_cursor = result.cursor
    return output


__all__ = ["UltraGenerationActivity", "UltraGenerationActivityState", "UltraForwardTrial", "ACTIVITY_FIELD",
    "has_cortical_runtime", "execution_read", "invocation_activity", "generation_trial",
    "commit_generation_result", "causal_experts", "cortical_hidden", "retained_probe_observer"]


from .exact_prefix_reuse import register_native_pure_helpers as _register_wave_activity_helpers
_register_wave_activity_helpers(globals())
