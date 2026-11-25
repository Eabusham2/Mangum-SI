"""Actual connected-Standard leaf routes and invocation-owned source history.

Never constructs a decoder, flattens parents, owns a sampler or substitutes a
leaf Brain. The public merged-Standard boundary remains closed until routed
execution, continuation and learning have all been joined and qualified.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import re
import sys
import threading
import weakref

import torch

from .standard_regional import causal_standard_experts, StandardRegionalCleanupError
from .standard_regional_generation import (StandardGenerationActivity, StandardGenerationActivityImage,
    StandardBestPickBinding, standard_activity_source_fields)
from .standard_regional_history import (_PrivateWork, _HistoryRoot,
    StandardRegionalContribution)

ACTIVITY_FIELD = "last_generation_connected_standard_activity"
FORMAT = "omni-connected-standard-generation"
_KEY = object()
_GROUPS = weakref.WeakSet()
_ROUTES = weakref.WeakSet()
_SELECTIONS = weakref.WeakSet()
_POINTS = weakref.WeakSet()
_HISTORY_BINDINGS = weakref.WeakSet()
_LEAF_TRIALS = weakref.WeakSet()
_TAPE_SHELLS = weakref.WeakSet()
_TAPE_INITIALIZED = weakref.WeakSet()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value): return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _valid_sha(value): return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def _close_after_failure(owner, operation):
    try: owner.close()
    except BaseException as cleanup:
        failure = StandardRegionalCleanupError(owner)
        failure.operation_error = operation
        raise failure from cleanup


def _retain_failed_tape(cohort, error):
    owner = getattr(error, "retirement_owner", None)
    if (type(owner) is _ReadoutTape and not any(owner is value for value in cohort.retired_tapes)
            and not any(owner is value for value in cohort._building_tapes)):
        cohort.retired_tapes.append(owner)


def _text(value):
    return type(value) is str and bool(value) and "\0" not in value and len(value.encode()) <= 4096


def _validate_route_record(route):
    from .standard_regional_layout import validate_standard_regional_geometry
    if (type(route) is not dict or set(route) != {"indices", "identities", "descriptorSha256", "owner", "geometry"}
            or type(route["indices"]) not in (tuple, list) or not route["indices"]
            or any(type(index) is not int or index < 0 for index in route["indices"])
            or type(route["identities"]) not in (tuple, list) or len(route["identities"]) != len(route["indices"])
            or any(type(item) not in (tuple, list) or len(item) != 3 or not _text(item[0]) or not _text(item[1])
                or not _valid_sha(item[2]) for item in route["identities"])
            or not _valid_sha(route["descriptorSha256"]) or not _text(route["owner"])
            or type(route["geometry"]) is not dict
            or validate_standard_regional_geometry(route["geometry"]) != route["geometry"]):
        raise ValueError("connected Standard continuation lost its exact qualified leaf provenance")


def _validate_readout_seal(seal):
    if type(seal) not in (tuple, list): raise ValueError("connected Standard readout seal is not closed data")
    if len(seal) == 2 and seal[0] == "verified-cold-numeric-rebuild" and _valid_sha(seal[1]): return
    if (len(seal) != 7 or not _valid_sha(seal[0]) or not _valid_sha(seal[1]) or not _valid_sha(seal[3])
            or seal[2] is not None and not _valid_sha(seal[2]) or seal[4] is not None and not _text(seal[4])
            or seal[5] is not None and (type(seal[5]) not in (tuple, list)
                or any(type(value) not in (str, bool, int, float) for value in seal[5]))
            or type(seal[6]) not in (tuple, list) or len(seal[6]) != 2
            or any(type(value) is not int or value < 0 for value in seal[6])):
        raise ValueError("connected Standard readout lost conditioning/epoch/route identity")


def _validate_tape_record(tape, route, history, branch):
    """Only declared page metadata is observed here; no I/O or quota call."""
    from .working_attention_paging import SavedActivityTensor
    from .standard_regional_layout import FORMAT as STATE_FORMAT, VERSION as STATE_VERSION
    root = history["root"]
    if tape is None:
        if root is not None: raise ValueError("connected Standard accepted history omitted its actual readout witnesses")
        return
    if (root is None or type(tape) is not dict or set(tape) != {"keys", "entries"}
            or type(tape["keys"]) not in (tuple, list) or type(tape["entries"]) is not list
            or tuple(tape["keys"]) != tuple(item[0] for item in root["records"])
            or len(tape["keys"]) != len(tape["entries"])):
        raise ValueError("connected Standard tape does not cover its exact selected source window")
    geometry = route["geometry"]
    original = root["state"]["activity"]
    batch, dtype, device = original.shape[0], original.dtype, original.device
    def page(value, shape, *, optional=False):
        if value is None and optional: return
        if (type(value) is not SavedActivityTensor or value._closed or tuple(value.shape) != shape
                or value.dtype != dtype or value.device != device):
            raise ValueError("connected Standard source witness has foreign paged geometry")
    for key, entry in zip(tape["keys"], tape["entries"]):
        if (type(entry) is not dict or set(entry) != {"key", "seal", "readout", "before", "after"} or entry["key"] != key):
            raise ValueError("connected Standard tape changed source order or closed fields")
        _validate_readout_seal(entry["seal"])
        page(entry["readout"], (batch, geometry["width"]))
        for name in ("before", "after"):
            state = entry[name]
            if (type(state) is not dict or set(state) != {"format", "version", "owner", "geometry", "position", "activity", "recentInput", "branches"}
                    or state["format"] != STATE_FORMAT + "-state" or type(state["version"]) is not int or state["version"] != STATE_VERSION
                    or state["owner"] != route["owner"] or state["geometry"] != geometry
                    or type(state["position"]) is not int or state["position"] < 0):
                raise ValueError("connected Standard tape changed an actual physical state witness")
            shape = (batch, geometry["regions"], geometry["width"])
            page(state["activity"], shape); page(state["recentInput"], shape)
            page(state["branches"], (batch, geometry["regions"], 2, geometry["width"]), optional=branch is None)
        if entry["after"]["position"] != entry["before"]["position"] + 1:
            raise ValueError("connected Standard witness lost its one actual selected physical transition")


def current_best_pick(root):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    binding = None if frame is None else getattr(frame, "connected_standard_best_pick_binding", None)
    if binding is not None:
        if type(binding) is not ConnectedStandardBestPickBinding: raise ValueError("connected Standard branch scope is untyped")
        binding.require(root)
    return binding


class ConnectedStandardBestPickBinding:
    def __init__(self, root, branch_id):
        if (not connected_standard_routes(root) or type(branch_id) is not str or not branch_id
                or "\0" in branch_id or len(branch_id.encode("utf-8")) > 4096):
            raise ValueError("connected Standard Best Pick requires its actual root/branch")
        self._root, self.branch_id, self._seal = weakref.ref(root), branch_id, (id(root), branch_id)

    def require(self, root):
        if self._root() is not root or self._seal != (id(root), self.branch_id) or not connected_standard_routes(root):
            raise ValueError("connected Standard branch belongs to another original root")
        return self.branch_id


class _ReadoutEntry:
    """Derived paged output plus actual selected physical state witnesses."""
    def __init__(self, runtime, key, seal, readout, before, after):
        from .working_attention_paging import WorkingAttentionPager
        pager = runtime.working_pager
        if type(pager) is not WorkingAttentionPager:
            raise ValueError("connected Standard readouts require the actual shared working pager")
        self.key, self.seal, self.pager, self.closed = key, seal, pager, False
        self.readout, self.before, self.after = None, None, None
        try:
            self.readout = pager.save_activation(readout)
            self.before = self._capture(before)
            self.after = self._capture(after)
        except BaseException as operation: _close_after_failure(self, operation); raise

    def _capture(self, state):
        record = state.record()
        result = {key: value for key, value in record.items() if key not in ("activity", "recentInput", "branches")}
        try:
            for key in ("activity", "recentInput", "branches"):
                value = record[key]
                result[key] = None if value is None else self.pager.save_activation(value)
            return result
        except BaseException:
            self._close_state(result); raise

    @staticmethod
    def _close_state(record):
        if record is None: return
        for key in ("activity", "recentInput", "branches"):
            value = record.get(key)
            if value is not None: value.close()

    @staticmethod
    def _fork_state(record):
        result = {key: value for key, value in record.items() if key not in ("activity", "recentInput", "branches")}
        result.update(activity=None, recentInput=None, branches=None)
        try:
            for key in ("activity", "recentInput", "branches"):
                value = record[key]
                result[key] = None if value is None else value.fork()
            return result
        except BaseException:
            _ReadoutEntry._close_state(result); raise

    @classmethod
    def _empty(cls, pager):
        result = object.__new__(cls)
        result.key = result.seal = None
        result.pager, result.closed = pager, False
        result.readout = result.before = result.after = None
        return result

    def fork(self, *, _staged=None):
        if self.closed: raise ValueError("connected Standard readout entry is closed")
        result = self._empty(self.pager) if _staged is None else _staged
        result.key, result.seal, result.pager, result.closed = self.key, self.seal, self.pager, False
        result.readout = result.before = result.after = None
        try:
            result.readout = self.readout.fork()
            result.before, result.after = self._fork_state(self.before), self._fork_state(self.after)
            return result
        except BaseException as operation: _close_after_failure(result, operation); raise

    def restore_before(self, runtime):
        if self.closed: raise ValueError("connected Standard source witness was retired")
        record = dict(self.before)
        for key in ("activity", "recentInput", "branches"):
            value = record[key]
            record[key] = None if value is None else value.restore()
        return runtime.restore_state(record)

    def record(self):
        if (set(vars(self)) != {"key", "seal", "pager", "closed", "readout", "before", "after"} or self.closed):
            raise ValueError("connected Standard paged entry is closed or has unmapped fields")
        return {"key": self.key, "seal": self.seal, "readout": self.readout, "before": self.before, "after": self.after}

    @classmethod
    def from_record(cls, runtime, record, *, _staged=None):
        from .working_attention_paging import SavedActivityTensor
        if (type(record) is not dict or set(record) != {"key", "seal", "readout", "before", "after"}
                or type(record["key"]) is not str or type(record["readout"]) is not SavedActivityTensor
                or record["readout"].pager is not runtime.working_pager):
            raise ValueError("connected Standard readout image has another closed protocol")
        result = cls._empty(runtime.working_pager) if _staged is None else _staged
        result.key, result.pager, result.closed = record["key"], runtime.working_pager, False
        # Cold binding never blesses old process-local cache epochs. The
        # authenticated actual state witnesses support explicit numeric
        # reinterpretation under the newly bound current source instead.
        result.seal = ("verified-cold-numeric-rebuild", _digest(record["seal"]))
        result.readout = result.before = result.after = None
        try:
            result.readout = record["readout"].fork()
            for name in ("before", "after"):
                state = record[name]
                if (type(state) is not dict or set(state) != {"format", "version", "owner", "geometry", "position", "activity", "recentInput", "branches"}
                        or state["owner"] != runtime.owner_id or state["geometry"] != runtime.geometry
                        or type(state["position"]) is not int or state["position"] < 0
                        or any(state[key] is not None and type(state[key]) is not SavedActivityTensor
                            for key in ("activity", "recentInput", "branches"))
                        or any(state[key] is not None and state[key].pager is not runtime.working_pager
                            for key in ("activity", "recentInput", "branches"))):
                    raise ValueError("connected Standard source witness has foreign state geometry")
                setattr(result, name, cls._fork_state(state))
            return result
        except BaseException as operation: _close_after_failure(result, operation); raise

    def close(self):
        if self.closed: return
        if self.readout is not None: self.readout.close(); self.readout = None
        self._close_state(self.before); self.before = None
        self._close_state(self.after); self.after = None
        self.closed = True


class _ReadoutTape:
    """Current-context, derived paging only; accepted neural history is separate."""
    @classmethod
    def shell(cls, runtime):
        result = object.__new__(cls)
        result.runtime, result.keys, result.entries = runtime, (), {}
        result.batch, result.best_pick, result.closed, result.retired = 0, False, False, []
        result.custody, result.resource_owner = None, None
        result.known_admission_lease = None
        result.admission_pending, result.admission_error, result.custody_owned = False, None, False
        _TAPE_SHELLS.add(result)
        return result

    def _known_custody(self):
        from .standard_regional import _Custody
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        value = self.custody
        return (type(value) is _Custody and value.runtime is self.runtime and value in self.runtime._custodies
            and type(value.lease) is _PolicyResourceLease and type(value.lease._lease) is SharedAllocationLease
            and value.lease._lease.kind == "ram" and self.resource_owner is not None
            and value.lease._lease.ledger is self.resource_owner.ledger)

    def _admission_fate(self, operation):
        if self._known_custody():
            self.custody_owned, self.admission_pending = True, False
            return
        from .shared_resource_ledger import SharedAllocationLease
        trace = operation.__traceback__
        while trace is not None:
            frame = trace.tb_frame
            # Only the actual canonical reserve frame can acknowledge a
            # lower grant whose wrapper/RETURN ACK failed. Arbitrary error
            # attributes/profile frames/typed-looking objects grant nothing.
            if (frame.f_code is self.resource_owner.reserve.__code__
                    and frame.f_locals.get("self") is self.resource_owner.policy
                    and frame.f_locals.get("operation") == "Standard connected exact readout/source-witness tape metadata"):
                lease = frame.f_locals.get("lease")
                if type(lease) is SharedAllocationLease and lease.kind == "ram" and lease.ledger is self.resource_owner.ledger:
                    self.known_admission_lease, self.admission_pending = lease, False
                    return
            trace = trace.tb_next
        if self.resource_owner.known_pre_admission_refusal(operation): self.admission_pending = False

    def __init__(self, runtime, keys, *, batch, best_pick):
        if self not in _TAPE_SHELLS or self in _TAPE_INITIALIZED or self.runtime is not runtime:
            raise ValueError("connected tape initialization needs its new exact retained shell")
        _TAPE_INITIALIZED.add(self)
        from .working_attention_paging import WorkingAttentionPager
        if type(runtime.working_pager) is not WorkingAttentionPager:
            raise ValueError("connected Standard tape requires its original actual working pager")
        self.runtime, self.keys, self.entries = runtime, tuple(keys), {}
        self.batch, self.best_pick = batch, best_pick
        self.closed, self.retired = False, []
        self.custody, self.resource_owner = None, None
        self.known_admission_lease = None
        self.admission_pending, self.admission_error, self.custody_owned = False, None, False
        if type(batch) is not int or batch < 1 or type(best_pick) is not bool:
            raise ValueError("connected Standard tape needs its actual batch/compartment geometry")
        # Account for the real page/owner inventory, not a fixed leaf/token
        # cap. Eight bytes is conservative for every supported floating state;
        # payload pages themselves remain charged by the actual shared pager.
        maximum = max(1, runtime.working_pager.device_tile_budget_bytes // 32)
        def pages(shape):
            count = math.prod(shape)
            if count <= maximum: return 1
            row = math.prod(shape[1:])
            if row <= maximum:
                rows = max(1, maximum // row)
                return (shape[0] + rows - 1) // rows
            return shape[0] * pages(shape[1:])
        state = (batch, runtime.regions, runtime.width)
        per_entry_pages = pages((batch, runtime.width)) + 4 * pages(state)
        if best_pick: per_entry_pages += 2 * pages((batch, runtime.regions, 2, runtime.width))
        size = (8192 + sum(512 + len(key.encode()) * 4 for key in self.keys)
            + len(self.keys) * (4096 + (5 + 2 * int(best_pick)) * 1024 + per_entry_pages * 2048))
        sensory = runtime._modules["sensory"]
        binding = sensory.__dict__.get("_connected_binding")
        from .standard_sensory import _ConnectedSensoryBinding
        if type(binding) is not _ConnectedSensoryBinding: raise ValueError("connected tape has no issued real resource owner")
        binding.require(sensory)
        self.resource_owner = binding.owner
        from .standard_regional import StandardRegionalRevisiting
        target = runtime._acquire
        if getattr(target, "__self__", None) is not runtime or getattr(target, "__func__", None) is not StandardRegionalRevisiting._acquire:
            raise ValueError("connected tape cannot use a substituted resource acquisition target")
        self.admission_pending = True
        try:
            self.custody = target(size, "Standard connected exact readout/source-witness tape metadata")
            if not self._known_custody(): raise ValueError("connected tape received an unissued RAM custody")
            self.custody_owned, self.admission_pending = True, False
        except BaseException as operation:
            self.admission_error = operation  # retains original cause/traceback and any lower exact owner
            self._admission_fate(operation)
            raise

    def put(self, entry):
        if self.closed or entry.key not in self.keys or entry.key in self.entries:
            raise ValueError("connected Standard tape repeats or invents source identity")
        self.entries[entry.key] = entry
        if any(value is entry for value in self.retired):
            self.retired.remove(entry)

    def _stage(self):
        entry = _ReadoutEntry._empty(self.runtime.working_pager)
        # The tape owns this exact shell BEFORE any save/fork reservation.
        # A failed page close leaves it here for the same owner's retry.
        self.retired.append(entry)
        return entry

    def capture(self, key, seal, readout, before, after):
        entry = self._stage()
        entry.__init__(self.runtime, key, seal, readout, before, after)
        self.put(entry)
        return entry

    def copy_entry(self, source):
        entry = self._stage()
        source.fork(_staged=entry)
        self.put(entry)
        return entry

    def fork(self, *, _staged):
        result = _staged
        try:
            result.__init__(self.runtime, self.keys, batch=self.batch, best_pick=self.best_pick)
            for key in self.keys: result.copy_entry(self.entries[key])
            return result
        except BaseException as operation:
            try: result.close()
            except BaseException as error:
                failure = StandardRegionalCleanupError(result)
                failure.operation_error = operation
                raise failure from error
            raise

    def record(self):
        if (self not in _TAPE_SHELLS or self not in _TAPE_INITIALIZED
                or set(vars(self)) != {"runtime", "keys", "entries", "batch", "best_pick", "closed", "retired", "custody", "resource_owner", "known_admission_lease", "admission_pending", "admission_error", "custody_owned"}
                or self.closed or self.admission_pending or not self.custody_owned or self.retired or set(self.entries) != set(self.keys)):
            raise ValueError("connected Standard tape has incomplete source coverage")
        return {"keys": self.keys, "entries": [self.entries[key].record() for key in self.keys]}

    @classmethod
    def from_record(cls, runtime, record, *, _staged):
        if (type(record) is not dict or set(record) != {"keys", "entries"}
                or type(record["keys"]) not in (tuple, list) or type(record["entries"]) is not list
                or any(type(key) is not str for key in record["keys"])
                or len(set(record["keys"])) != len(record["keys"]) or len(record["keys"]) != len(record["entries"])):
            raise ValueError("connected Standard readout tape lost closed source coverage")
        first = record["entries"][0] if record["entries"] else None
        if first is None or type(first) is not dict:
            raise ValueError("connected Standard tape has no actual physical state witness")
        result = _staged
        try:
            result.__init__(runtime, record["keys"], batch=first["readout"].shape[0], best_pick=first["before"]["branches"] is not None)
            for key, entry in zip(result.keys, record["entries"]):
                if entry.get("key") != key: raise ValueError("connected Standard tape source order changed")
                staged = result._stage()
                result.put(_ReadoutEntry.from_record(runtime, entry, _staged=staged))
            return result
        except BaseException as operation:
            try: result.close()
            except BaseException as error:
                failure = StandardRegionalCleanupError(result)
                failure.operation_error = operation
                raise failure from error
            raise

    def close(self):
        if self.closed: return
        while self.retired:
            self.retired[0].close(); self.retired.pop(0)
        while self.entries:
            key = next(iter(self.entries))
            self.entries[key].close(); del self.entries[key]
        if self.custody_owned and self.custody is not None:
            self.custody.close(); self.custody = None
        if self.known_admission_lease is not None:
            self.known_admission_lease.release(); self.known_admission_lease = None
        if self.admission_pending:
            failure = RuntimeError("connected tape retains unresolved pre-return RAM admission; cleanup is not settled")
            failure.retirement_owner, failure.operation_error = self, self.admission_error
            raise failure
        self.closed = True


class StandardConnectedRoute:
    def __init__(self, key, root, binding, *, source_scope=None):
        if key is not _KEY: raise TypeError("connected Standard routes are privately issued")
        self._root, self.binding = weakref.ref(root), binding
        self.decoder, self.runtime = binding.decoder, binding.runtime
        self.source_scope = source_scope
        route = self._physical_suffix(root)
        self.indices = tuple(index for _node, index, _region, _identity, _decoder, _hub in route)
        self.identities = tuple((identity.region_id, identity.parent_id, identity.generation_sha256)
            for _node, _index, _region, identity, _decoder, _hub in route)
        _ROUTES.add(self)

    def _physical_suffix(self, root):
        if self.source_scope is None: return self.binding.route
        from .connected_execution_owner import StandardInheritedSourceBinding
        if type(self.source_scope) is not StandardInheritedSourceBinding or self.source_scope.decoder is not root:
            raise ValueError("inherited Standard local route has no exact original generation root")
        self.source_scope.require_routes()
        for position, (_node, _index, _region, _identity, decoder, _hub) in enumerate(self.binding.route):
            if decoder() is root: return self.binding.route[position:]
        raise ValueError("inherited Standard source is not the actual registered outer-path suffix")

    def require(self, root=None):
        physical = self._physical_suffix(self._root())
        if (self not in _ROUTES or set(vars(self)) != {"_root", "binding", "decoder", "runtime", "indices", "identities", "source_scope"}
                or self.indices != tuple(index for _node, index, _region, _identity, _decoder, _hub in physical)
                or self.identities != tuple((identity.region_id, identity.parent_id, identity.generation_sha256)
                    for _node, _index, _region, identity, _decoder, _hub in physical)
                or self.decoder is not self.binding.decoder or self.runtime is not self.binding.runtime):
            raise ValueError("connected Standard route is copied, foreign or changed")
        decoder, runtime = self.decoder(), self.runtime()
        if self._root() is None or root is not None and self._root() is not root:
            raise ValueError("connected Standard route belongs to another original root")
        actual, leaf = self.binding.require(self.binding.sensory())
        if (actual is not runtime or leaf is not decoder
                or self.source_scope is None and self.binding.owner.decoder is not self._root()):
            raise ValueError("connected Standard registered leaf changed")
        return decoder, runtime

    def author_brain(self):
        if self.source_scope is not None:
            self.source_scope.require_live()
            return self.source_scope.brain
        return self.binding.owner.brain()

    def record(self):
        decoder, runtime = self.require()
        return {"indices": self.indices, "identities": self.identities,
            "descriptorSha256": decoder.config.native_architecture["sha256"],
            "owner": runtime.owner_id, "geometry": dict(runtime.geometry)}

    def cue(self, value):
        decoder = self._root()
        for index in self.indices:
            if value is not None: value = value.split(decoder.widths, dim=-1)[index]
            decoder = decoder.regions[index].decoder
        return value


def connected_standard_routes(decoder):
    from .connected_regions import ConnectedOmniDecoder
    if type(decoder) is not ConnectedOmniDecoder: return ()
    result, owner = [], None
    for node in decoder.modules():
        sensory = getattr(node, "__dict__", {}).get("_connected_binding")
        if sensory is None: continue
        from .standard_sensory import _ConnectedSensoryBinding
        if type(sensory) is not _ConnectedSensoryBinding: raise ValueError("foreign connected Standard attachment")
        sensory.require(node)
        if owner is not None and sensory.owner is not owner: raise ValueError("connected graph spans different brain owners")
        owner = sensory.owner
        result.append(sensory)
    if owner is None: return ()
    from .connected_execution_owner import current_standard_source
    source_scope = current_standard_source(decoder)
    root = owner.decoder if source_scope is None else source_scope.require_routes().decoder
    # Nested operators share the ONE top-root invocation/cohort. The route
    # stays qualified against that same actual registered loaded graph.
    prefix = None
    if decoder is root: prefix = ()
    else:
        for binding in result:
            for depth, (node, _index, _region, _identity, child_decoder, _hub) in enumerate(binding.route):
                if child_decoder() is decoder:
                    prefix = tuple(item[1] for item in binding.route[:depth]); break
            if prefix is not None: break
    if prefix is None: raise ValueError("nested Standard operator is outside its actual root")
    routes = tuple(StandardConnectedRoute(_KEY, root, binding, source_scope=source_scope) for binding in result)
    if len({route.indices for route in routes}) != len(routes): raise ValueError("connected Standard leaf route is duplicated")
    return routes


def require_connected_standard_application(brain):
    """Bind the existing application pager to EVERY retained Standard leaf.

    This verifies actual registered owners after the ordinary recursive
    configure_working_attention caller (birth, load and RCC). A descriptor or
    readiness declaration is not a learned-runtime receipt. No decoder, model,
    state, sampler or replacement sensory owner is constructed here.
    """
    connected = brain.__dict__.get("_connected_regions")
    if connected is None: return ()
    from .standard_sensory import _connected_leaves
    expected = tuple(_connected_leaves(connected))
    if not expected: return ()  # Old native16 connected graphs stay unchanged.
    from .brain import AdaptiveBrain
    if (type(brain) is not AdaptiveBrain or brain.decoder is not connected.decoder
            or brain.modalities is not connected.modalities
            or getattr(brain.decoder, "native_core_pager", None) is not brain.core_pager):
        raise ValueError("Standard application binding lost its actual connected Brain/decoder/hub/core pager")
    working = brain.__dict__.get("working_attention_pager")
    if (working is None or working.resource_policy is not brain.resource_policy or working._closed
            or getattr(brain.decoder, "working_attention_pager", None) is not working):
        raise ValueError("Standard connected application requires its actual live shared working pager")
    routes = connected_standard_routes(brain.decoder)
    paths = tuple(tuple(index for _node, index, _region in path) for path, _region, _runtime, _hub, _components in expected)
    if tuple(route.indices for route in routes) != paths:
        raise ValueError("Standard application omitted/duplicated a preserved qualified regional route")
    for route, (_path, region, runtime, hub, components) in zip(routes, expected):
        decoder, actual = route.require(brain.decoder)
        binding = route.binding
        if (decoder is not region.decoder or actual is not runtime or binding.hub() is not hub
                or binding.owner.brain() is not brain or binding.owner.policy is not brain.resource_policy
                or binding.owner.pager is not brain.core_pager or runtime.working_pager is not working
                or decoder.native_core_pager is not brain.core_pager
                or getattr(decoder, "working_attention_pager", None) is not working
                or any(reference() is not component for reference, component in zip(binding.components, components))):
            raise ValueError("Standard connected execution split from an original model/sensory/resource owner")
    return routes


def connected_standard_application_record(brain):
    """Cold assembly DATA derived from actual original registered owners.

    This is compared after the real bounded load in the existing full-merge
    verifier. It never grants construction, readiness or a learned-model
    replacement; the birth configurations/parent identities remain original.
    """
    routes = require_connected_standard_application(brain)
    if not routes: return None
    from .model import PackedAdaptiveBitLinear
    nodes = dict(brain.decoder.named_modules())
    records, identities = [], set()
    for route in routes:
        _decoder, runtime = route.require(brain.decoder)
        prefix = "".join("regions.%s.decoder." % index for index in route.indices) + "standard_regional"
        owners = []
        for name, node in runtime.named_modules():
            if type(node) is not PackedAdaptiveBitLinear: continue
            path = prefix + ("." + name if name else "")
            if nodes.get(path) is not node or id(node) in identities:
                raise ValueError("Standard assembly lost/aliased an actual retained regional or sensory owner")
            identities.add(id(node)); owners.append("decoder." + path)
        if not owners: raise ValueError("Standard assembly omitted a retained leaf's actual learned refinements")
        records.append({"route": route.record(), "ownerPaths": owners,
            "sensoryRoles": ["vision", "image", "audio", "video"]})
    return {"format": "omni-standard-connected-application", "version": 1, "leaves": records}


class _LeafStream:
    """Same history algorithm as trial_chunks, fed precomputed peer chunks."""
    def __init__(self, activity, prior_tape, seal):
        self.activity, self.history, self.source = activity, activity.history, activity.source
        self.runtime = activity.runtime
        self.current = self.predecessor = self.custody = self.work = self.contribution = self.candidate = None
        self.end = self.dtype = self.readout = None
        self.closed, self.phase_entered = False, False
        self.prior_tape, self.seal, self.tape, self.shadow = prior_tape, seal, None, None
        if self.source is None or activity.pending is not None: raise RuntimeError("connected leaf has no prepared selected source")
        self.phase = self.history._operation("connected-private-regional-source")
        self.phase.__enter__()
        self.phase_entered = True
        try:
            self.source.validate()
            self.signature, self.original = self.runtime.generation_signature(), self.history._root
            original, source = self.original, self.source
            if original is not None:
                if source.generated_length < original.source_frontier: raise ValueError("connected Standard history cannot rewind")
                prior = dict(original.records)
                if any(key in prior and prior[key] != digest for key, digest in source.records):
                    raise ValueError("connected Standard retained source changed")
                if not original.cycle <= source.internal_cycle <= original.cycle + 1:
                    raise ValueError("connected Standard internal cycle skipped/repeated")
            frontier = 0 if original is None else original.source_frontier
            columns = [column for column, key in enumerate(source.keys)
                if key.startswith("text:") and int(key.split(":")[1]) >= frontier
                or key.startswith("exact:") and (original is None or source.exact_binding != original.exact_binding)]
            if sum(source.keys[column].startswith("text:") for column in columns) != source.generated_length - frontier:
                raise ValueError("connected Standard cannot invent evicted unseen input")
            if columns and columns[-1] != len(source.keys) - 1: columns.append(len(source.keys) - 1)
            self.reinterpret = not columns and original is not None and source.internal_cycle == original.cycle
            self.columns = columns or [len(source.keys) - 1]
            self.expected, self.consumed = set(self.columns), set()
            self.tape = _ReadoutTape.shell(self.runtime)
            self.tape.__init__(self.runtime, source.keys, batch=source.window.shape[0], best_pick=self.history.best_pick)
        except BaseException:
            self.close(); raise

    def push(self, position, hidden, context):
        source, runtime = self.source, self.runtime
        if (self.closed or type(position) is not int or position < 0 or self.end is not None and position != self.end
                or hidden.ndim != 3 or hidden.shape[1] < 1 or hidden.shape[0] != source.window.shape[0]
                or hidden.shape[2] != runtime.width or position + hidden.shape[1] > source.window.shape[1]
                or hidden.device != source.window.device or not hidden.is_floating_point()
                or self.dtype is not None and hidden.dtype != self.dtype
                or context is not None and (context.shape != hidden.shape or context.device != hidden.device or context.dtype != hidden.dtype)):
            raise ValueError("connected Standard precomputed chunk lost exact source coverage")
        self.end, self.dtype = position + hidden.shape[1], hidden.dtype
        if self.work is None:
            self.custody = self.history._root_custody(source, hidden.shape[0], hidden.element_size())
            self.work = _PrivateWork(self.custody)
            if self.original is None:
                self.current = self.work.own(runtime.initial_state(hidden.shape[0], device=hidden.device,
                    dtype=hidden.dtype, best_pick=self.history.best_pick))
            else:
                base = self.original.predecessor if self.reinterpret else self.original.state
                if base is None: raise ValueError("connected Standard lost its retained predecessor")
                self.current = self.work.own(base.fork())
        for local in range(hidden.shape[1]):
            column = position + local
            key = source.keys[column]
            old_entry = None if self.prior_tape is None else self.prior_tape.entries.get(key)
            if column not in self.expected:
                if old_entry is None: raise ValueError("connected Standard lacks its genuine older source witness")
                if old_entry.seal == self.seal:
                    self.readout = old_entry.readout.restore()
                    self.tape.copy_entry(old_entry)
                    if self.shadow is not None: self.work.retire(self.shadow); self.shadow = None
                else:
                    # Explicit numeric regional reinterpretation of ALREADY
                    # computed peer chunks. This shadow never becomes an
                    # accepted transition, learner or external action.
                    if self.shadow is None: self.shadow = self.work.own(old_entry.restore_before(runtime))
                    self.readout, state = runtime.step(hidden[:, local], self.shadow,
                        context=None if context is None else context[:, local], best_pick=self.history.best_pick)
                    self.work.own(state); self.work.retire(self.shadow); self.shadow = state
                    entry = self.tape.copy_entry(old_entry)
                    entry.readout.close(); entry.readout = runtime.working_pager.save_activation(self.readout)
                    entry.seal = self.seal
                continue
            if self.predecessor is not None: self.work.retire(self.predecessor)
            self.predecessor = self.work.own(self.current.fork())
            if column == self.columns[-1]:
                self.contribution = self.work.own(StandardRegionalContribution(runtime, hidden.shape[0], hidden.device,
                    best_pick=self.history.best_pick, source_tokens=len(source.records)))
            from .standard_action_selection import capture_standard_transition
            from contextlib import nullcontext
            with (capture_standard_transition(runtime, hidden[:, local], self.current,
                    context=None if context is None else context[:, local], best_pick=self.history.best_pick)
                    if column == self.columns[-1] else nullcontext(None)) as selected:
                self.readout, state = runtime.step(hidden[:, local], self.current,
                    context=None if context is None else context[:, local], best_pick=self.history.best_pick,
                    _contributions=self.contribution if column == self.columns[-1] else None)
                if selected is not None: selected.finish(self.readout)
            self.work.own(state)
            self.tape.capture(key, self.seal, self.readout, self.predecessor, state)
            self.work.retire(self.current); self.current = state
            self.consumed.add(column)

    def finish(self):
        if self.closed or self.consumed != self.expected: raise ValueError("connected Standard omitted an actual transition")
        self.source.validate()
        if self.runtime.generation_signature() != self.signature: raise RuntimeError("connected Standard learned source changed")
        original, source = self.original, self.source
        self.candidate = _HistoryRoot(state=self.current, predecessor=self.predecessor, readout=self.readout,
            source_frontier=source.generated_length, exact_binding=source.exact_binding, records=source.records,
            cue_sha=source.cue_sha, cycle=source.internal_cycle, revision=1 if original is None else original.revision + 1,
            custody=self.custody, contribution=self.contribution)
        self.contribution.record()
        for key in self.source.keys:
            if key in self.tape.entries: continue
            entry = None if self.prior_tape is None else self.prior_tape.entries.get(key)
            if entry is None or entry.seal != self.seal:
                raise ValueError("connected Standard incremental cache omitted required reinterpretation")
            self.tape.copy_entry(entry)
        self.tape.record()
        if self.shadow is not None: self.work.retire(self.shadow); self.shadow = None
        self.work.adopt(self.current); self.work.adopt(self.predecessor); self.work.adopt(self.contribution)
        self.work.custody = None
        trial = ConnectedStandardLeafTrial(_KEY, self.history, original, self.candidate, source, self.signature)
        self.candidate = self.current = self.predecessor = self.custody = None
        self.activity.pending = trial
        self.closed = True; self.phase.__exit__(None, None, None); self.phase_entered = False
        return trial

    def close(self):
        if self.closed:
            if self.tape is not None: self.tape.close(); self.tape = None
            return
        try:
            if self.candidate is not None: self.history._retire(self.candidate, committed=False); self.candidate = None
            if self.tape is not None: self.tape.close(); self.tape = None
            if self.work is not None:
                try: self.work.close()
                except BaseException:
                    if self.work not in self.history._retired_work: self.history._retired_work.append(self.work)
                    raise
            elif self.custody is not None: self.custody.close()
        finally:
            self.closed = True
            if self.phase_entered:
                self.phase.__exit__(None, None, None); self.phase_entered = False


class _SelectionPoint:
    """One preallocated accepted family; no per-leaf publication fields."""
    def __init__(self, key, owner, roots, tapes, previous):
        if key is not _KEY: raise TypeError("connected selection points are privately issued")
        self.owner, self.roots, self.tapes, self.previous = owner, tuple(roots), tuple(tapes), previous
        self.revision = 0 if previous is None else previous.revision + 1
        self.acknowledged = previous is None
        _POINTS.add(self)


class _HistorySelectionBinding:
    def __init__(self, key, actor, history, index):
        if key is not _KEY: raise TypeError("connected history bindings are privately issued")
        self.actor, self.history, self.index = actor, weakref.ref(history), index
        _HISTORY_BINDINGS.add(self)
    def require(self, history):
        actor = self.actor
        if (self not in _HISTORY_BINDINGS or type(actor) is not _ConnectedSelection or actor not in _SELECTIONS
                or self.history() is not history or actor.histories[self.index] is not history
                or history.__dict__.get("_connected_root_binding") is not self):
            raise ValueError("connected history lost its exact issued all-leaf selection binding")
        return actor


def connected_history_root(history, binding):
    if type(binding) is not _HistorySelectionBinding: raise ValueError("foreign connected history binding")
    actor = binding.require(history)
    actor.require_read()
    return actor.point.roots[binding.index]


def close_connected_history(history, binding):
    if type(binding) is not _HistorySelectionBinding: raise ValueError("foreign connected history cleanup binding")
    actor = binding.require(history)
    if not actor.closing: raise RuntimeError("a connected history must retire through its complete family owner")
    with history._lock:
        if history._closed: return
        if history._phase is not None:
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code is close_connected_history.__code__ and frame.f_locals.get("history") is history:
                    raise RuntimeError("cannot reenter active connected history retirement")
                frame = frame.f_back
            if history._phase != "history-retirement" or threading.get_ident() != actor.host_thread:
                raise RuntimeError("cannot close active connected Standard history")
            history._phase = None  # stale cleanup ACK only; actor.closing still denies ALL source reads
        history._phase = "history-retirement"
        try:
            while history._retired_work:
                history._retired_work[0].close(); history._retired_work.pop(0)
            while history._retired:
                history._retired[0].close(); history._retired.pop(0)
            root = actor.point.roots[binding.index]
            if root is not None: root.close()
            history.runtime.retry_cleanup()
            history._closed = True
        finally: history._phase = None


class _ConnectedSelection:
    def __init__(self, key, cohort, histories, tapes):
        if key is not _KEY: raise TypeError("connected selection actors are privately issued")
        self.cohort, self.histories = weakref.ref(cohort), tuple(histories)
        self.closing, self.closed, self.phase = False, False, None
        self.host_thread = threading.get_ident()
        self.point = _SelectionPoint(_KEY, self, (history.__dict__["_root"] for history in self.histories), tapes, None)
        self.bindings = tuple(_HistorySelectionBinding(_KEY, self, history, index) for index, history in enumerate(self.histories))
        _SELECTIONS.add(self)

    def bind(self):
        # Entire actor/point/binding family already exists and is retained by
        # the unpublished cohort before these metadata-only installations.
        for history, binding in zip(self.histories, self.bindings):
            if history.__dict__.get("_connected_root_binding") not in (None, binding):
                raise ValueError("connected history already has another actual selection actor")
            history.__dict__["_connected_root_binding"] = binding
            history.__dict__["_root"] = None  # no stale independent accepted-root slot

    def require_read(self):
        if (self not in _SELECTIONS or self.closed or self.closing or self.point not in _POINTS
                or self.point.owner is not self or len(self.point.roots) != len(self.histories)
                or len(self.point.tapes) != len(self.histories)):
            raise RuntimeError("connected selected family is closed, retiring or foreign")

    def require_bound(self):
        self.require_read()
        for history, binding in zip(self.histories, self.bindings):
            binding.require(history)
            if history.__dict__["_root"] is not None:
                raise ValueError("connected history acquired an independent accepted-root authority")

    def selected(self, point):
        if self not in _SELECTIONS or point not in _POINTS or point.owner is not self: return False
        if point.acknowledged: return True
        current = self.point
        while current is not None:
            if current not in _POINTS or current.owner is not self: raise RuntimeError("foreign connected selection lineage")
            if current is point: return True
            current = current.previous
        return False

    def prepare(self, roots, tapes):
        self.require_bound()
        if self.phase is not None or self.point.previous is not None:
            raise StandardRegionalCleanupError(self.cohort(), committed=True)
        return _SelectionPoint(_KEY, self, roots, tapes, self.point)

    def recover_phase(self):
        """Reconcile only an escaped ACK phase, never publish another point."""
        if self.phase is None: return
        if threading.get_ident() != self.host_thread:
            raise RuntimeError("connected selection fate belongs to its original host thread")
        frame = sys._getframe(1)
        # A NEW call into the same fixed retry endpoint may reconcile an old
        # escaped frame; any older live publication/retirement frame forbids
        # callback reentry. No saved flag or caller boolean authorizes this.
        if (frame.f_code is ConnectedStandardCandidate.commit.__code__ and getattr(frame.f_locals.get("self"), "actor", None) is self
                or frame.f_code is _ConnectedSelection.retire_displaced.__code__ and frame.f_locals.get("self") is self):
            frame = frame.f_back
        while frame is not None:
            if (frame.f_code is ConnectedStandardCandidate.commit.__code__ and getattr(frame.f_locals.get("self"), "actor", None) is self
                    or frame.f_code is _ConnectedSelection.retire_displaced.__code__ and frame.f_locals.get("self") is self):
                raise RuntimeError("connected selection cannot reconcile inside its original active operation")
            frame = frame.f_back
        if self.phase not in ("publishing-point", "retiring-displaced-point"):
            raise RuntimeError("connected selection has an unknown unresolved phase")
        self.phase = None

    def publish(self, point, group):
        if (group not in _GROUPS or group.actor is not self or group.point is not point
                or self.cohort() is not group.cohort or group.cohort.pending is not group
                or threading.get_ident() != self.host_thread
                or self.phase != "publishing-point" or self.point is not point.previous
                or point.owner is not self or point not in _POINTS or point.tapes is not group.tapes
                or point.roots != tuple(trial._candidate for trial in group.trials)
                or any(history._phase != "publish-connected-regional-source" for history in self.histories)):
            raise RuntimeError("connected selection CAS has no exact original group/predecessor")
        self.point = point  # single authoritative accepted-family CAS

    def retire_displaced(self):
        self.recover_phase()
        if self.phase is not None: raise RuntimeError("connected selection cleanup cannot reenter publication/retirement")
        self.phase = "retiring-displaced-point"
        try:
            while self.point.previous is not None:
                old = self.point.previous
                # Acknowledgement loss can repeat only these exact idempotent
                # closes. The accepted point never changes or republishes.
                for root in old.roots:
                    if root is not None: root.close()
                for tape in old.tapes:
                    if tape is not None: tape.close()
                # This receipt caches an already-proven ACTUAL selected
                # predecessor before unlinking it. An unselected candidate
                # at the same revision can never gain fate from a number.
                old.acknowledged = True
                self.point.previous = old.previous
        except BaseException as error:
            failure = StandardRegionalCleanupError(self.cohort(), committed=True)
            failure.operation_error = error
            raise failure from error
        finally: self.phase = None

    def begin_close(self):
        self.recover_phase()
        if self.phase is not None: raise RuntimeError("cannot retire connected selection during actual publication/cleanup")
        self.closing = True  # revoke every leaf read BEFORE the first close


class ConnectedStandardLeafTrial:
    def __init__(self, key, owner, original, candidate, source, signature):
        if key is not _KEY: raise TypeError("connected leaf trials are privately issued")
        self.owner, self.original, self._candidate = owner, original, candidate
        self.source, self.signature, self.group, self._closed = source, signature, None, False
        _LEAF_TRIALS.add(self)
    @property
    def committed(self): return self.group is not None and self.group.committed
    @property
    def closed(self): return self._closed or self.committed
    @property
    def candidate(self): return None if self.closed else self._candidate
    @property
    def readout(self):
        if self.closed: raise RuntimeError("connected leaf trial is closed")
        return self._candidate.readout
    def close(self):
        if self.closed: return
        self.owner._retire(self._candidate, committed=False)
        self._closed = True
    def commit(self):
        raise RuntimeError("one connected leaf cannot publish outside its actual complete selection point")


def require_connected_leaf_trial(trial, history):
    if type(trial) is not ConnectedStandardLeafTrial or trial not in _LEAF_TRIALS or trial.owner is not history:
        raise ValueError("connected Standard source has a foreign actual leaf trial")


class ConnectedStandardCandidate:
    def __init__(self, key, cohort, trials, tapes):
        if key is not _KEY: raise TypeError("connected Standard candidate is privately issued")
        self.cohort, self.trials, self._closed = cohort, tuple(trials), False
        self.tapes = tuple(tapes)
        self.actor = cohort._selection
        self.point = self.actor.prepare((trial.candidate for trial in self.trials), self.tapes)
        _GROUPS.add(self)
        for trial in self.trials: trial.group = self

    @property
    def committed(self): return self.actor.selected(self.point)
    @property
    def closed(self): return self._closed or self.committed

    def commit(self):
        if self in _GROUPS and self.committed:
            if self.actor.point is not self.point:
                raise RuntimeError("an older selected point cannot be delivered as the current forward")
            self.actor.recover_phase()
            self.cohort.retry_tape_cleanup()
            return  # SAME known selected point; no second CAS/forward
        if (self not in _GROUPS or self.closed or self.cohort.pending is not self
                or set(vars(self)) != {"cohort", "trials", "_closed", "tapes", "actor", "point"}
                or len(self.trials) != len(self.cohort.routes) or len(self.tapes) != len(self.trials)):
            raise ValueError("connected Standard selected result lost its actual cohort")
        self.cohort.require()
        if threading.get_ident() != self.actor.host_thread:
            raise RuntimeError("connected selection publication is host-thread only")
        if any(type(trial) is not ConnectedStandardLeafTrial or trial not in _LEAF_TRIALS or trial.group is not self
                or trial is not activity.pending or trial.owner is not activity.history
                or type(tape) is not _ReadoutTape or tape.runtime is not activity.runtime or tape.keys != trial.source.keys
                for trial, tape, activity in zip(self.trials, self.tapes, self.cohort.activities)):
            raise ValueError("connected Standard selected group changed an actual leaf candidate/source")
        if self.actor is not self.cohort._selection or self.actor.point is not self.point.previous or self.actor.phase is not None:
            raise RuntimeError("connected Standard selected point lost its exact expected predecessor")
        self.actor.phase = "publishing-point"
        try:
            with ExitStack() as stack:
                for trial in self.trials: stack.enter_context(trial.owner._operation("publish-connected-regional-source"))
                for trial, root in zip(self.trials, self.point.roots):
                    if trial.closed or trial.owner._root is not trial.original or trial._candidate is not root:
                        raise RuntimeError("connected Standard candidate predecessor changed")
                    trial.source.validate()
                    if trial.owner.runtime.generation_signature() != trial.signature:
                        raise RuntimeError("connected Standard learned owner changed before publication")
                # The ONLY accepted-family linearization point. Every bound
                # history getter and trial fate resolves this same pointer.
                self.actor.publish(self.point, self)
        except BaseException as operation:
            if self.committed:
                failure = StandardRegionalCleanupError(self.cohort, committed=True)
                failure.operation_error = operation
                raise failure from operation
            raise
        finally: self.actor.phase = None
        self.cohort.retry_tape_cleanup()

    def close(self):
        if self.closed: return
        for trial in self.trials: trial.close()
        for tape in self.tapes: tape.close()
        self._closed = True


class ConnectedStandardActivity:
    def __init__(self, root, *, branch_id=None):
        routes = connected_standard_routes(root)
        if not routes or any(route._root() is not root for route in routes):
            raise ValueError("connected Standard invocation needs its exact complete root")
        self._root, self.routes = weakref.ref(root), routes
        self.activities, self.pending, self.streams, self.closed = [], None, None, False
        self._selection, self._building_tapes = None, [None] * len(routes)
        self.retired_tapes, self.seals = [], None
        self.needs_rebuild = False
        self.branch_id = branch_id
        self._executing, self._preparing, self._forward_code = False, False, type(root)._generation_step_bounded.__code__
        try:
            for route in routes:
                decoder, _runtime = route.require(root)
                self.activities.append(StandardGenerationActivity(decoder,
                    binding=None if branch_id is None else StandardBestPickBinding(decoder, branch_id)))
            self._bind_selection()
        except BaseException: self.close(); raise

    def root(self): return self._root()

    @property
    def tapes(self):
        actor = self._selection
        return actor.point.tapes if actor is not None and "point" in vars(actor) else self._building_tapes

    def _bind_selection(self):
        if self._selection is not None: raise RuntimeError("connected selected family is already issued")
        actor = object.__new__(_ConnectedSelection)
        self._selection = actor  # strong retirement custody BEFORE metadata construction/binding
        actor.__init__(_KEY, self, (activity.history for activity in self.activities), self._building_tapes)
        actor.bind()
        self._building_tapes = []

    def require(self):
        if (set(vars(self)) != {"_root", "routes", "activities", "pending", "streams", "closed", "_selection", "_building_tapes", "retired_tapes", "seals", "needs_rebuild", "branch_id", "_executing", "_preparing", "_forward_code"}
                or self.closed or self.root() is None
                or type(self.root())._generation_step_bounded.__code__ is not self._forward_code):
            raise ValueError("connected Standard activity is closed or has unmapped fields")
        if (type(self._selection) is not _ConnectedSelection or self._selection not in _SELECTIONS
                or self._building_tapes or self._selection.cohort() is not self or self._selection.phase is not None):
            raise RuntimeError("connected Standard family has no settled actual selection actor")
        self._selection.require_bound()
        if (len(self.routes) != len(self.activities) or len(self.routes) != len(self.tapes)
                or not self.routes or any(route._root() is not self.root() for route in self.routes)):
            raise ValueError("connected Standard activity lost its complete original leaf set")
        decoders, runtimes, frontier = set(), set(), None
        for route, activity in zip(self.routes, self.activities):
            decoder, runtime = route.require(self.root())
            if (type(activity) is not StandardGenerationActivity or activity.closed or activity.root() is not decoder
                    or activity.runtime is not runtime or id(decoder) in decoders or id(runtime) in runtimes
                    or activity.history.best_pick != (self.branch_id is not None)
                    or (None if activity.binding is None else activity.binding.require(decoder)) != self.branch_id):
                raise ValueError("connected Standard activity lost its registered leaf")
            decoders.add(id(decoder)); runtimes.add(id(runtime))
            root = activity.history._root
            selected = (activity.cycle, None if root is None else (root.source_frontier, root.exact_binding,
                root.records, root.cycle, root.revision, root.state.position))
            if frontier is None: frontier = selected
            elif selected != frontier:
                raise ValueError("connected Standard activity is not one all-leaf selected frontier")

    def require_window(self, decoder, window):
        self.require()
        if self._preparing or self._executing and decoder is self.root():
            raise RuntimeError("connected Standard source/forward callback cannot reenter its actual root")
        if not self.activities or self.activities[0].source is None:
            raise ValueError("connected Standard invocation lost its prepared original window")
        original = self.activities[0].source.window
        if decoder is self.root():
            if window is not original: raise ValueError("connected Standard forward replaced its prepared source")
        elif (window.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
                or window.storage_offset() != original.storage_offset() or window.stride() != original.stride()
                or window.dtype != original.dtype or window.device != original.device
                or window.shape[0] != original.shape[0] or not 0 < window.shape[1] <= original.shape[1]):
            raise ValueError("nested Standard window is not its actual root-prefix view")

    def prepare(self, window, *, generated_length, window_start=0, exact_count=0, exact_proof=None, cue=None):
        self.require()
        if self.streams is not None or self._preparing:
            raise RuntimeError("connected Standard source cannot be replaced inside its active private forward")
        self._preparing = True
        try:
            self._prepare_source(window, generated_length=generated_length, window_start=window_start,
                exact_count=exact_count, exact_proof=exact_proof, cue=cue)
        finally: self._preparing = False

    def _prepare_source(self, window, *, generated_length, window_start, exact_count, exact_proof, cue):
        if self._selection.point.previous is not None:
            raise StandardRegionalCleanupError(self, committed=True)
        if self.pending is not None: self.pending.close(); self.pending = None
        from .ultra_cursor_cache import signature_source
        # Pin the entire real decoder source BEFORE any leaf quota callback.
        # No-version inference cues use the same raw per-leaf cue digests,
        # never omit the actual parameter/placement epoch from the seal.
        epoch = self.root()._generation_signature(cue)
        if epoch is None: epoch = self.root()._generation_signature(None)
        epoch = signature_source(epoch)
        for route, activity in zip(self.routes, self.activities):
            activity.prepare(window, generated_length=generated_length, window_start=window_start,
                exact_count=exact_count, exact_proof=exact_proof, cue=route.cue(cue))
            current = self.root()._generation_signature(cue)
            if current is None: current = self.root()._generation_signature(None)
            if signature_source(current) != epoch:
                raise ValueError("connected Standard owner epoch changed during source admission")
        from .residual_loop import layer_loop_identity
        self.seals = tuple((_digest(route.record()), activity.source.cue_sha, activity.source.exact_binding,
            _digest((signature_source(activity.runtime.generation_signature()), epoch)), self.branch_id, layer_loop_identity(),
            (activity.source.window_start, activity.source.exact_count))
            for route, activity in zip(self.routes, self.activities))
        self.needs_rebuild = any(tape is not None and any(key in tape.entries and tape.entries[key].seal != seal
            for key in activity.source.keys) for tape, activity, seal in zip(self.tapes, self.activities, self.seals))

    def begin(self):
        self.require()
        caller = sys._getframe(1)
        if (caller.f_code is not self._forward_code or caller.f_locals.get("self") is not self.root()
                or self.streams is not None or self._executing or self._preparing):
            raise RuntimeError("connected Standard forward is not its actual original root execution")
        if self.seals is None or len(self.seals) != len(self.routes):
            raise RuntimeError("connected Standard forward has no complete prepared source")
        streams = []
        self.streams = streams
        self._executing = True
        try:
            for activity, tape, seal in zip(self.activities, self.tapes, self.seals):
                stream = object.__new__(_LeafStream)
                streams.append(stream)
                stream.__init__(activity, tape, seal)
        except BaseException:
            self._executing = False
            self.abort(); raise

    def push(self, decoder, position, hidden, context, *, previous_sum=None, previous_count=0):
        caller = sys._getframe(1)
        if caller.f_code is not self._forward_code or not self._executing:
            raise RuntimeError("connected Standard chunks must come from the actual original decoder forward")
        if self.streams is None: raise RuntimeError("connected Standard precomputed forward was not prepared")
        for route, stream in zip(self.routes, self.streams):
            if route.decoder() is decoder:
                value, _ = causal_standard_experts(decoder, hidden, previous_sum=previous_sum, previous_count=previous_count)
                stream.push(position, value, context)
                return stream.readout
        raise ValueError("precomputed Standard leaf belongs to another connected root")

    def finish(self):
        caller = sys._getframe(1)
        if (caller.f_code is not self._forward_code or caller.f_locals.get("self") is not self.root()
                or not self._executing):
            raise RuntimeError("connected Standard selected candidate needs its actual completed root forward")
        trials = []
        try:
            for stream in self.streams: trials.append(stream.finish())
            tapes = [stream.tape for stream in self.streams]
            self.pending = ConnectedStandardCandidate(_KEY, self, trials, tapes)
            for stream in self.streams: stream.tape = None
            self.streams = None
            self._executing = False
            return {route.decoder(): trial.readout for route, trial in zip(self.routes, trials)}
        except BaseException:
            self._executing = False
            for trial in trials: trial.close()
            self.abort(); raise

    def abort(self):
        if self._executing or self._preparing:
            raise RuntimeError("cannot close connected Standard history from an active forward callback")
        if self.streams is None: return
        streams = self.streams
        while streams:
            streams[-1].close(); streams.pop()
        self.streams = None

    def abort_after_forward(self, root):
        caller = sys._getframe(1)
        if (root is not self.root() or caller.f_code is not self._forward_code or caller.f_locals.get("self") is not root):
            raise RuntimeError("connected Standard abort needs the actual unwound original forward")
        self._executing = False
        self.abort()

    def internal_cycle(self):
        self.require()
        if self._preparing or self._executing or self.streams is not None or any(activity.pending is not None and not activity.pending.closed for activity in self.activities):
            raise RuntimeError("connected Standard internal time cannot advance partially selected work")
        # Validate the complete cohort first; the following scalar writes have
        # no quota/readback callback or half-advanced leaf fate.
        next_cycle = self.activities[0].cycle + 1
        for activity in self.activities: activity.cycle = next_cycle

    def settle_unselected(self):
        """Retire only unselected private work; never rewind accepted roots."""
        if self._selection is not None: self._selection.recover_phase()
        self.abort()
        if self.pending is not None and not self.pending.committed:
            self.pending.close(); self.pending = None
        for activity in self.activities:
            if activity.pending is not None:
                activity.pending.close(); activity.pending = None
            while activity.history._retired_work:
                activity.history._retired_work[0].close(); activity.history._retired_work.pop(0)
            while activity.history._retired:
                activity.history._retired[0].close(); activity.history._retired.pop(0)
        self.retry_tape_cleanup()
        if self.pending is not None and self.pending.closed: self.pending = None

    @contextmanager
    def _source_fence(self):
        from .ultra_execution_sources import tensor_leaves, fingerprint
        from .standard_regional_tensor_read import standard_source_read_fence
        source = activity_source_fields(self)
        reader = self.activities[0].runtime._source_reader
        with standard_source_read_fence(tensor for _path, tensor in tensor_leaves(source)):
            before = fingerprint(source, device_read=reader)
            yield
            if fingerprint(activity_source_fields(self), device_read=reader) != before:
                raise ValueError("connected Standard source changed during all-leaf capture admission")

    def fork(self):
        self.require()
        if self.streams is not None: raise RuntimeError("unfinished connected Standard computation cannot fork")
        if self.pending is not None and not self.pending.closed: raise RuntimeError("unselected connected Standard candidate cannot fork")
        if any(activity.pending is not None and not activity.pending.closed for activity in self.activities):
            raise RuntimeError("partially completed connected leaf work cannot be omitted by a fork")
        if self._selection.point.previous is not None or self.retired_tapes or any(activity.history._retired or activity.history._retired_work for activity in self.activities):
            raise RuntimeError("connected Standard fork must retain and settle its actual source cleanup")
        result = None
        try:
            with self._source_fence(): result = self._fork_admitted()
            return result
        except BaseException as operation:
            if result is not None: _close_after_failure(result, operation)
            raise

    def _fork_admitted(self):
        result = object.__new__(ConnectedStandardActivity)
        result._root, result.routes, result.branch_id = self._root, self.routes, self.branch_id
        result._executing, result._preparing, result._forward_code = False, False, self._forward_code
        result.activities, result.pending, result.streams, result.closed = [], None, None, False
        result._selection, result._building_tapes = None, []
        result.retired_tapes, result.seals, result.needs_rebuild = [], self.seals, self.needs_rebuild
        try:
            for activity in self.activities: result.activities.append(activity.fork())
            for tape in self.tapes:
                if tape is None: result._building_tapes.append(None); continue
                staged = _ReadoutTape.shell(tape.runtime)
                result._building_tapes.append(staged)
                try: tape.fork(_staged=staged)
                except BaseException as error: _retain_failed_tape(result, error); raise
            result._bind_selection()
            return result
        except BaseException as operation: _close_after_failure(result, operation); raise

    def portable(self):
        self.require()
        if self.streams is not None or self.pending is not None and not self.pending.closed:
            raise RuntimeError("connected Standard capture requires its actual selected boundary")
        if any(activity.pending is not None and not activity.pending.closed for activity in self.activities):
            raise RuntimeError("connected Standard capture cannot discard a partially completed leaf candidate")
        if self._selection.point.previous is not None or self.retired_tapes or any(activity.history._retired or activity.history._retired_work for activity in self.activities):
            raise RuntimeError("connected Standard capture cannot discard unresolved source retirement")
        result = None
        try:
            with self._source_fence(): result = self._portable_admitted()
            return result
        except BaseException as operation:
            if result is not None: _close_after_failure(result, operation)
            raise

    def _portable_admitted(self):
        images, tapes = [], []
        captured = object.__new__(ConnectedStandardActivityImage)
        captured._record = {"activities": images, "tapes": []}
        captured._owned_tapes, captured._seal = tapes, None
        try:
            for activity in self.activities: images.append(activity.portable())
            for tape in self.tapes:
                if tape is None: tapes.append(None); continue
                staged = _ReadoutTape.shell(tape.runtime)
                tapes.append(staged)
                try: tape.fork(_staged=staged)
                except BaseException as error:
                    owner = getattr(error, "retirement_owner", None)
                    if type(owner) is _ReadoutTape and not any(owner is value for value in tapes): tapes.append(owner)
                    raise
            captured.__init__({"format": FORMAT, "version": 1,
                "routes": [route.record() for route in self.routes], "activities": images,
                "tapes": [None if tape is None else tape.record() for tape in tapes], "branchId": self.branch_id}, owned_tapes=tapes)
            return captured
        except BaseException as operation: _close_after_failure(captured, operation); raise

    def close(self):
        if self.closed: return
        if self._preparing: raise RuntimeError("cannot close connected Standard during original source admission")
        self.abort()
        if self.pending is not None: self.pending.close(); self.pending = None
        actor = self._selection
        if type(actor) is _ConnectedSelection and actor in _SELECTIONS: actor.begin_close()
        for activity in self.activities: activity.close()
        for tape in self.tapes:
            if tape is not None: tape.close()
        self.retry_tape_cleanup()
        if type(actor) is _ConnectedSelection and actor in _SELECTIONS: actor.closed = True
        self.closed = True

    def retry_tape_cleanup(self):
        actor = self._selection
        if type(actor) is _ConnectedSelection and actor in _SELECTIONS: actor.retire_displaced()
        while self.retired_tapes:
            self.retired_tapes[0].close(); self.retired_tapes.pop(0)


class ConnectedStandardActivityImage:
    def __init__(self, record, *, owned_tapes=None):
        if "_record" not in vars(self):
            self._record = ({"activities": record.get("activities", []), "tapes": record.get("tapes", [])}
                if type(record) is dict else None)
        self._owned_tapes, self._seal = owned_tapes, None
        self._validate(record)
        # Own only metadata containers. All Tensor pages/history images keep
        # their actual existing RCC custody; no second activity is invented.
        self._record = dict(record, routes=[dict(route, indices=tuple(route["indices"]),
            identities=tuple(tuple(item) for item in route["identities"]), geometry=dict(route["geometry"]))
            for route in record["routes"]], activities=list(record["activities"]),
            tapes=[None if tape is None else {"keys": tuple(tape["keys"]), "entries": [dict(entry,
                before=dict(entry["before"], geometry=dict(entry["before"]["geometry"])),
                after=dict(entry["after"], geometry=dict(entry["after"]["geometry"])))
                for entry in tape["entries"]]} for tape in record["tapes"]])
        self._seal = self._signature()

    @staticmethod
    def _validate(record):
        if (type(record) is not dict or set(record) != {"format", "version", "routes", "activities", "tapes", "branchId"}
                or record["format"] != FORMAT or type(record["version"]) is not int or record["version"] != 1
                or type(record["routes"]) is not list or type(record["activities"]) is not list
                or not record["routes"] or len(record["routes"]) != len(record["activities"])
                or type(record["tapes"]) is not list or len(record["tapes"]) != len(record["routes"])
                or any(type(value) is not StandardGenerationActivityImage for value in record["activities"])):
            raise ValueError("connected Standard image needs its closed actual leaf activity protocol")
        branch = record["branchId"]
        if branch is not None and (type(branch) is not str or not branch or "\0" in branch or len(branch.encode()) > 4096):
            raise ValueError("connected Standard branch identity is invalid")
        keys, frontier = set(), None
        for route, activity, tape in zip(record["routes"], record["activities"], record["tapes"]):
            _validate_route_record(route)
            key = tuple(route["indices"])
            if key in keys: raise ValueError("connected Standard image duplicates a leaf")
            keys.add(key)
            # The original addresses must be inventoried before any history
            # byte reader can invoke a device-admission callback.
            saved = standard_activity_source_fields(activity)
            if saved["branchId"] != branch: raise ValueError("connected Standard leaves changed Best Pick source")
            history = saved["history"]
            if history["owner"] != route["owner"] or history["geometry"] != route["geometry"]:
                raise ValueError("connected Standard route and retained history disagree")
            root = history["root"]
            selected = (saved["cycle"], None if root is None else (root["sourceFrontier"], root["exactBinding"],
                tuple(tuple(item) for item in root["records"]), root["cycle"], root["revision"], root["state"]["position"]))
            if frontier is None: frontier = selected
            elif frontier != selected:
                raise ValueError("connected Standard image is not one all-leaf accepted frontier")
            _validate_tape_record(tape, route, history, branch)

    def _signature(self):
        from .ultra_execution_sources import tensor_leaves, fingerprint
        from .standard_regional_tensor_read import standard_source_read_fence
        record = self._record
        self._validate(record)
        sources = [{"activity": standard_activity_source_fields(activity), "tape": tape}
            for activity, tape in zip(record["activities"], record["tapes"])]
        # Fence ALL original leaf storages before the FIRST device/quota call,
        # not one leaf at a time after other leaves have become baselines.
        with standard_source_read_fence(tensor for _path, tensor in tensor_leaves(sources)):
            signatures = []
            for activity, source in zip(record["activities"], sources):
                activity.record()
                signatures.append(fingerprint(source, device_read=activity.history._source_reader))
            self._validate(record)
            return _digest((record["routes"], record["branchId"])), tuple(signatures)

    def record(self):
        if self._record is None: raise ValueError("connected Standard image is closed")
        if self._signature() != self._seal:
            raise ValueError("connected Standard image changed its original paged history/source witnesses")
        return self._record

    def fork(self):
        record = self.record()
        images, tapes = [], []
        result = object.__new__(ConnectedStandardActivityImage)
        result._record = dict(record, activities=images, tapes=tapes)
        result._owned_tapes, result._seal = None, None
        try:
            for image in record["activities"]: images.append(image.fork())
            # Fork each actual pager-owned leaf; no data flags can issue a
            # readout owner or replace a source witness.
            for tape in record["tapes"]:
                if tape is None: tapes.append(None); continue
                entries = []
                tapes.append({"keys": tape["keys"], "entries": entries})
                for entry in tape["entries"]:
                    copied = {"key": entry["key"], "seal": entry["seal"], "readout": None, "before": None, "after": None}
                    entries.append(copied)
                    copied["readout"] = entry["readout"].fork()
                    copied["before"] = _ReadoutEntry._fork_state(entry["before"])
                    copied["after"] = _ReadoutEntry._fork_state(entry["after"])
            result.__init__(dict(record, activities=images, tapes=tapes))
            self.record()
            return result
        except BaseException as operation: _close_after_failure(result, operation); raise

    def bind_verified(self, root):
        record, routes = self.record(), connected_standard_routes(root)
        actual = [route.record() for route in routes]
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if canonical(actual) != canonical(record["routes"]):
            raise ValueError("connected Standard continuation belongs to different learned geometry/provenance")
        result = object.__new__(ConnectedStandardActivity)
        result._root, result.routes, result.branch_id = weakref.ref(root), routes, record["branchId"]
        result._executing, result._preparing, result._forward_code = False, False, type(root)._generation_step_bounded.__code__
        result.activities, result.pending, result.streams, result.closed = [], None, None, False
        result._selection, result._building_tapes = None, []
        result.retired_tapes, result.seals, result.needs_rebuild = [], None, True
        try:
            for route, image in zip(routes, record["activities"]):
                decoder, _runtime = route.require(root)
                result.activities.append(image.bind_verified(decoder))
            for route, tape in zip(routes, record["tapes"]):
                _decoder, runtime = route.require(root)
                if tape is None: result._building_tapes.append(None); continue
                staged = _ReadoutTape.shell(runtime)
                result._building_tapes.append(staged)
                try: _ReadoutTape.from_record(runtime, tape, _staged=staged)
                except BaseException as error: _retain_failed_tape(result, error); raise
            result._bind_selection()
            result.require()
            self.record()
            return result
        except BaseException as operation: _close_after_failure(result, operation); raise

    def close(self):
        if self._record is None: return
        for image in self._record["activities"]: image.close()
        if self._owned_tapes is not None:
            for tape in self._owned_tapes:
                if tape is not None: tape.close()
        else:
            for tape in self._record["tapes"]:
                if tape is None: continue
                for entry in tape["entries"]:
                    if entry["readout"] is not None: entry["readout"].close()
                    _ReadoutEntry._close_state(entry["before"]); _ReadoutEntry._close_state(entry["after"])
        self._record = None


def activity_source_fields(value):
    if type(value) is ConnectedStandardActivityImage:
        if set(vars(value)) != {"_record", "_owned_tapes", "_seal"} or value._record is None:
            raise ValueError("connected Standard source image is closed or has unmapped fields")
        value._validate(value._record)
        return {"format": FORMAT, "version": 1, "routes": value._record["routes"],
            "branchId": value._record["branchId"], "tapes": value._record["tapes"], "sourceSeal": value._seal,
            "activities": [standard_activity_source_fields(activity) for activity in value._record["activities"]]}
    if type(value) is not ConnectedStandardActivity: raise ValueError("foreign connected Standard source")
    value.require()
    if value.streams is not None or value._preparing or value._executing:
        raise RuntimeError("unfinished connected Standard private work requires its actual cleanup before source capture")
    pending = value.pending
    if pending is not None and (type(pending) is not ConnectedStandardCandidate or pending not in _GROUPS
            or pending.cohort is not value or len(pending.trials) != len(value.activities)
            or len(pending.tapes) != len(pending.trials)
            or any(trial is not activity.pending for trial, activity in zip(pending.trials, value.activities))):
        raise ValueError("connected Standard source has a foreign or partial candidate group")
    return {"routes": [route.record() for route in value.routes], "branchId": value.branch_id,
        "acceptedSelectionPoint": (id(value._selection.point), value._selection.point.revision),
        "displacedSelectionPoint": None if value._selection.point.previous is None else id(value._selection.point.previous),
        "actualForwardCode": id(value._forward_code), "privateForwardActive": value._executing,
        "conditioningSeals": value.seals, "cacheRebuildRequired": value.needs_rebuild,
        "activities": [standard_activity_source_fields(activity) for activity in value.activities],
        "tapes": [None if tape is None else tape.record() for tape in value.tapes],
        "retiredTapes": [tape.record() for tape in value.retired_tapes],
        "pending": None if value.pending is None or value.pending.closed else {
            "committed": value.pending.committed, "trials": [standard_activity_source_fields(activity) for activity in value.activities],
            "tapes": [tape.record() for tape in value.pending.tapes]},
        "streams": None}


def invocation_activity(decoder):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    if frame is None: raise RuntimeError("connected Standard execution needs its actual invocation")
    routes = connected_standard_routes(decoder)
    if not routes: return None
    root = routes[0]._root()
    state = frame.state_for(root)
    value = state.get(ACTIVITY_FIELD)
    if value is None:
        binding = current_best_pick(root)
        value = ConnectedStandardActivity(root, branch_id=None if binding is None else binding.require(root))
        state[ACTIVITY_FIELD] = value
    if type(value) is not ConnectedStandardActivity or value.root() is not root:
        raise ValueError("connected Standard invocation has foreign activity")
    value._selection.recover_phase()
    value.require()
    binding = current_best_pick(root)
    if value.branch_id != (None if binding is None else binding.require(root)):
        raise ValueError("connected Standard activity changed its original selected branch source")
    return value


def commit_generation_result(value):
    candidate = getattr(value, "_connected_standard_trial", None)
    if type(candidate) is not ConnectedStandardCandidate or candidate not in _GROUPS:
        raise ValueError("connected Standard result lost its actual selected candidate")
    try: candidate.commit()
    finally:
        if candidate.committed: del value._connected_standard_trial


def forward_leaf(decoder, hidden, context, *, attention_mask=None):
    """Use the original leaf once, after existing peer/block computation."""
    from .standard_regional import standard_regional_for
    runtime = standard_regional_for(decoder)
    if runtime is None: raise ValueError("connected Standard dispatch selected a non-Standard leaf")
    sensory = runtime._modules["sensory"]
    sensory._require_runtime()
    value, _routing = causal_standard_experts(decoder, hidden, attention_mask=attention_mask)
    return runtime(value, context=context, attention_mask=attention_mask)


def drive_generation(root, iterator, *, binding=None, resume_cursor=None):
    from .generation_invocation import (GenerationInvocation, GenerationMetadataOwner,
        GENERATION_FIELDS, current_generation_invocation)
    from .connected_execution_owner import current_standard_source
    original_source = current_standard_source(root)
    if original_source is not None: original_source.require_live()
    frame = current_generation_invocation()
    owned = frame is None
    if owned:
        frame = GenerationInvocation((name, node) for name, node in root.named_modules() if isinstance(node, GenerationMetadataOwner))
    if resume_cursor is not None:
        activity = getattr(resume_cursor, "connected_standard_activity", None)
        if type(activity) is not ConnectedStandardActivity or activity.root() is not root:
            raise ValueError("connected Standard resume requires its exact verified original cohort")
        if binding is None and activity.branch_id is not None: binding = ConnectedStandardBestPickBinding(root, activity.branch_id)
    if binding is not None:
        if type(binding) is not ConnectedStandardBestPickBinding: raise ValueError("connected Standard Best Pick source is untyped")
        binding.require(root)
        prior = getattr(frame, "connected_standard_best_pick_binding", None)
        if prior is not None and (type(prior) is not ConnectedStandardBestPickBinding or prior.require(root) != binding.require(root)):
            raise ValueError("connected Standard invocation cannot change its selected branch")
        frame.connected_standard_best_pick_binding = binding
    try:
        while True:
            try:
                with frame.activate(): event = next(iterator)
            except StopIteration as stopped:
                from .standard_regional_eligibility import snapshot_standard_contribution, RESULT_FIELD
                if type(stopped.value) not in (tuple, list) or len(stopped.value) != 2:
                    raise ValueError("connected Standard completion lost its actual output protocol")
                snapshot = snapshot_standard_contribution(frame, root, stopped.value[0])
                if snapshot is not None: setattr(stopped.value[0], RESULT_FIELD, snapshot)
                return stopped.value
            yield event
    finally:
        try:
            with frame.activate(): iterator.close()
        finally:
            if owned:
                activity_fields = {"last_generation_ultra_activity", "last_generation_standard_activity", ACTIVITY_FIELD}
                # Same actual declared owners/metadata as the direct Standard
                # driver, not copied model/weakref/parameter state. Validate
                # the complete names before writing any unscoped result slot.
                try:
                    for node in frame.owners.values():
                        if any(name not in GENERATION_FIELDS for name in frame.state_for(node)):
                            raise ValueError("connected generation produced an undeclared metadata field")
                    for node in frame.owners.values():
                        for name, value in frame.state_for(node).items():
                            if name not in GENERATION_FIELDS:
                                raise ValueError("connected generation metadata changed after declared-name validation")
                            if name not in activity_fields:
                                # The descriptor's actual unscoped storage is
                                # the owner's dict, not a caller's unrelated
                                # private frame active when this iterator ends.
                                node.__dict__[name] = value
                finally: frame.close_ultra_activity()
