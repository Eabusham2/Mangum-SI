"""Actual Basic decoder appends in the original Step/pager/RNG/Root fate.

Ordinary TernaryExpert/DecoderBlock constructors consume a closed native
queue. There is no second decoder/domain, decoded learned master, generic
callback issuer or independent optimizer. Saved topology augments born DATA.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import hashlib
from itertools import repeat
import math
import struct
import threading
import weakref

import torch

from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _tensor_binding, _safe_bytes
from .basic_brain_growth_layout import (BasicBrainGrowthEntry, basic_growth_entry_recipe, basic_growth_record,
    parse_basic_growth_entries, parse_basic_brain_growth, basic_nap_growth_layout, basic_nap_entry_roots)
from .basic_gain_layout import gain_leaf
from .basic_ternary_codec import iter_pack_trits, iter_pack_shared_scale


_KEY = object()
_CURRENT = ContextVar("omni_actual_basic_decoder_growth", default=None)
_FORESTS = weakref.WeakKeyDictionary()
_BATCHES, _SCOPES, _BIRTHS, _EVENTS, _RECEIPTS = (weakref.WeakSet() for _ in range(5))
_SOURCE_ORIGINS, _SCOPE_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_BOUND_OWNERS = weakref.WeakKeyDictionary()
_CURSORS, _FAMILIES = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_HEADERS = weakref.WeakKeyDictionary()
_PROTOTYPES = weakref.WeakKeyDictionary()
_EVENT_METADATA = weakref.WeakKeyDictionary()
_EVENT_ORIGINS = weakref.WeakKeyDictionary()
_NAMESPACES = weakref.WeakKeyDictionary()
_SLOW_RECORDS, _CLOSED_SCOPES = weakref.WeakSet(), weakref.WeakSet()
_SLOW_ORIGINS, _SLOW_SUFFIXES, _SLOW_RETIRING = (weakref.WeakKeyDictionary() for _ in range(3))
_SLOW_PHASES, _SLOW_CURSORS, _SLOW_TERMINALS = (weakref.WeakKeyDictionary() for _ in range(3))
_CUSTODY = set()
_NAP_ACTIVATIONS = weakref.WeakKeyDictionary()
_NAP_ACTIVATED = weakref.WeakSet()


def _root_module(root, path):
    """Resolve only actual registered structural paths; never reparent owners."""
    current = root
    for name in path.split("."):
        current = current._modules.get(name)
        if not isinstance(current, torch.nn.Module):
            raise BasicSourceIntegrityError("Basic growth parent path lost its actual native module")
    return current


def _nap_layout(decoder):
    from .nap_memory import NapMemoryLevel, validate_update_intervals
    result = {}
    for index, block in enumerate(decoder.blocks):
        levels = block.feed_forward._modules.get("nap_levels")
        if levels is None: continue
        if type(levels) is not torch.nn.ModuleList or not levels:
            raise BasicSourceIntegrityError("Basic Nap receiving-memory attachment is incomplete")
        if any(type(level) is not NapMemoryLevel or level.width != decoder.config.d_model for level in levels):
            raise BasicSourceIntegrityError("Basic Nap level has another native geometry")
        validate_update_intervals(tuple(level.interval for level in levels))
        for level in levels:
            level._check_layout()
            if not level.experts: raise BasicSourceIntegrityError("Basic Nap level has no actual constructed capacity")
        result[index] = tuple((level.interval, level.rank, len(level.experts)) for level in levels)
    return result


class _Event:
    def __init__(self, key, scope):
        if key is not _KEY: raise TypeError("Basic append events have no DATA/caller issuer")
        from .basic_brain_factory import _tree_record
        self.entry, self.buffers = scope.entry, scope.buffers
        self.roots = tuple((name, weakref.ref(value)) for name, value in scope.modules.items())
        self.records = _tree_record(scope.modules)
        self.admission = scope.admission
        fields, storages = [], []
        if scope.prototype_storage is not None:
            storages.append(scope.prototype_storage); scope.prototype_storage = None
        for record in self.records:
            module = record[1]()
            for field, witness in record[10]:
                if field == "inverse_frequency" and isinstance(witness, tuple):
                    value = witness[1]()
                    if value is not None:
                        fields.append((weakref.ref(module), field, weakref.ref(value)))
                        storages.append(value.untyped_storage()._weak_ref())
        _EVENT_METADATA[self] = self.admission, tuple(fields), tuple(storages)
        _EVENTS.add(self)
        _EVENT_ORIGINS[self] = self.entry, self.buffers, self.roots, self.records


def _require_event(event):
    original = _EVENT_ORIGINS.get(event)
    if (type(event) is not _Event or event not in _EVENTS or original is None
            or event.entry is not original[0] or event.buffers is not original[1]
            or event.roots is not original[2] or event.records is not original[3]):
        raise BasicSourceIntegrityError("Basic issued growth event changed its actual constructor-return receipt")
    return event


def _drop_event_buffers(event):
    original = _EVENT_METADATA.get(event)
    if original is None:
        if event.admission is not None: raise RuntimeError("Basic derived metadata lost its original admission record")
        return
    admission, fields, _storages = original
    if event.admission is not admission: raise BasicSourceIntegrityError("Basic growth changed its actual metadata admission")
    for reference, field, original in fields:
        module = reference()
        if module is None: continue
        current = module._buffers.get(field)
        if current is original(): module._buffers[field] = None
        elif current is not None: raise RuntimeError("Basic growth metadata cleanup refuses foreign storage")


def _retire_event_metadata(event):
    original = _EVENT_METADATA.get(event)
    if original is None:
        if event.admission is not None: raise RuntimeError("Basic growth metadata lost its actual retirement record")
        return
    admission, fields, storages = original
    remaining = []
    for storage in storages:
        if torch.UntypedStorage._expired(storage): torch.UntypedStorage._free_weak_ref(storage)
        else: remaining.append(storage)
    _EVENT_METADATA[event] = admission, fields, tuple(remaining)
    if remaining: raise BasicOwnerCleanupPending(event, RuntimeError("Basic actual derived growth storage is still aliased"))
    if event.admission is not admission: raise BasicSourceIntegrityError("Basic growth metadata release changed its original grant")
    admission.close(); event.admission = None
    _EVENT_METADATA.pop(event, None)


def register_basic_brain_growth(domain, decoder, plan):
    from .basic_brain_factory import _BUILD
    from . import model
    backend = _BUILD.get()
    if (backend is None or backend.domain is not domain or backend.plan is not plan
            or type(decoder) is not model.OmniDecoder or domain in _FORESTS):
        raise TypeError("Basic decoder growth enrolls only in its genuine born six-root constructor")
    _FORESTS[domain] = {"domain": weakref.ref(domain), "decoder": weakref.ref(decoder), "plan": weakref.ref(plan),
        "events": (), "pending": None, "containers": tuple((name, weakref.ref(getattr(decoder, name)),
            id(getattr(decoder, name)._modules)) for name in ("blocks", "experts", "expert_prototypes"))}


def _forest(domain):
    from .basic_native_factory import basic_brain_binding
    brain, plan = basic_brain_binding(domain)
    value = _FORESTS.get(domain)
    if (value is None or value["domain"]() is not domain or value["decoder"]() is not brain.decoder
            or value["plan"]() is not plan):
        raise TypeError("Basic decoder growth has no actual original six-root enrollment")
    for name, reference, identity in value["containers"]:
        container = reference()
        if getattr(brain.decoder, name) is not container or type(container) is not torch.nn.ModuleList or id(container._modules) != identity:
            raise BasicSourceIntegrityError("Basic growth cannot replace its original module-list containers")
    return value


def basic_brain_growth_record(domain):
    from .basic_connected_growth import basic_connected_growth_domain,basic_connected_growth_record
    if basic_connected_growth_domain(domain):return basic_connected_growth_record(domain)
    value = _forest(domain)
    pending = value["pending"]
    if pending is not None and pending.phase not in ("published", "retiring", "retired"):
        raise RuntimeError("Basic saved growth requires a complete actual append, not a constructor prefix")
    entries = tuple(_require_event(event).entry for event in value["events"])
    if any(entry.kind == "nap-expert" for entry in entries) and basic_nap_growth_layout(entries) != _nap_layout(value["decoder"]()):
        raise BasicSourceIntegrityError("Basic Nap receiving contacts differ from their exact growth history")
    return basic_growth_record(value["plan"](), entries)


def basic_brain_growth_buffers(domain):
    from .basic_connected_growth import basic_connected_growth_domain,basic_connected_growth_buffers
    if basic_connected_growth_domain(domain):return basic_connected_growth_buffers(domain)
    value = _forest(domain)
    events = list(value["events"])
    pending = value["pending"]
    if pending is not None and pending.event is not None and pending.event not in events: events.append(pending.event)
    result = []
    for event in events:
        _require_event(event)
        live = tuple(path for path, reference in event.roots
            if reference() is not None and _root_module(domain._root, path.rsplit(".", 1)[0])._modules.get(path.split(".")[-1]) is reference())
        result.extend(item for item in event.buffers if any(item.qualified_name.startswith(path + ".") for path in live))
    return tuple(result)


def require_basic_brain_growth_forest(domain, roots, born_records):
    """Validate only source-issued append roots, including own partial stores."""
    from .basic_brain_factory import _tree_record
    value = _forest(domain)
    expected = {item[0]: item for item in born_records}
    events = list(value["events"])
    pending = value["pending"]
    if pending is not None and pending.event is not None and pending.event not in events:
        require_basic_brain_growth(pending); events.append(pending.event)
    additions = {}
    for event in events:
        _require_event(event)
        for path, reference in event.roots:
            module = reference(); parent_path, key = path.rsplit(".", 1)
            root_name, _, suffix = parent_path.partition(".")
            container = _root_module(roots[root_name], suffix) if suffix else roots[root_name]
            actual = container._modules.get(key)
            if actual is None and pending is not None and event is pending.event: continue
            if actual is not module or module is None:
                raise BasicSourceIntegrityError("Basic append lost its actual constructor-return child")
            additions.setdefault(parent_path, []).append((key, reference))
            for record in event.records:
                if record[0] == path or record[0].startswith(path + "."):
                    if record[0] in expected: raise BasicSourceIntegrityError("Basic append aliases original module topology")
                    expected[record[0]] = record
    for path, added in additions.items():
        original = expected[path]
        children = original[6] + tuple(added)
        expected[path] = original[:6] + (children, tuple(key for key, _reference in children)) + original[8:]
    actual = _tree_record(roots)
    if len(actual) != len(expected) or any(expected.get(item[0]) != item for item in actual):
        raise BasicSourceIntegrityError("Basic current module tree differs from its born + actual appended children")
    return tuple(actual)


def basic_brain_growth_born_tree(domain, current_records):
    """Private COW captures its current control identities, not a new birth.

    Strip ONLY independently-issued appended subtrees from that receipt;
    their separate authenticated event records continue to prove them.
    """
    value = _forest(domain)
    paths = tuple(path for event in value["events"] for path, _reference in _require_event(event).roots)
    result = []
    for record in current_records:
        if any(record[0] == path or record[0].startswith(path + ".") for path in paths): continue
        if record[0] in {path.rsplit(".", 1)[0] for path in paths}:
            children = tuple((key, reference) for key, reference in record[6] if record[0] + "." + key not in paths)
            record = record[:6] + (children, tuple(key for key, _reference in children)) + record[8:]
        result.append(record)
    return tuple(result)


def basic_brain_growth_pending_owners(domain):
    from .basic_connected_growth import basic_connected_growth_domain,basic_connected_growth_pending_owners
    if basic_connected_growth_domain(domain):return basic_connected_growth_pending_owners(domain)
    value = _FORESTS.get(domain)
    scope = None if value is None else value["pending"]
    if scope is None: return ()
    require_basic_brain_growth(scope)
    result = []
    for source in scope.sources:
        reference = _BOUND_OWNERS.get(source)
        if reference is not None and reference() is not None and reference()._closed: continue
        owner = require_basic_brain_growth_source_custody(source, scope)
        if owner is not None: result.append((source.declaration.qualified_name, owner))
    return tuple(result)


def basic_brain_growth_projection_entry(owner, step=None):
    from .basic_native_factory import _OWNER_DOMAINS
    domain = _OWNER_DOMAINS.get(owner)
    if domain is None:
        return  # A standalone packed operator has no brain growth forest.
    from .basic_connected_growth import basic_connected_growth_domain,connected_growth_projection_entry
    if basic_connected_growth_domain(domain):return connected_growth_projection_entry(owner,step)
    value = _FORESTS.get(domain)
    if value is not None and value["pending"] is not None:
        raise RuntimeError("Basic projection cannot borrow an unfinished original growth constructor/fate")


def require_basic_brain_growth(scope):
    original = _SCOPE_ORIGINS.get(scope)
    if (type(scope) is not BasicBrainGrowthScope or scope not in _SCOPES or original is None
            or original[0]() is not scope.domain or original[1]() is not scope.decoder
            or scope.entry is not original[2] or scope.requests is not original[3] or scope.recipes is not original[4]
            or scope.buffers is not original[5] or id(scope.sources) != original[6]
            or threading.get_ident() != scope.thread or scope.thread != original[7]
            or scope.restore_source is not (None if original[8] is None else original[8]())
            or scope.methods is not original[9] or scope.backend is not original[10]()
            or tuple(scope.sources) != tuple(reference() for reference in original[11])
            or _CURSORS.get(scope) != scope.cursor or _FAMILIES.get(scope) is not scope.family
            or scope.batch is not (None if original[12] is None else original[12]())
            or scope.snapshot is not (None if original[13] is None else original[13]())
            or scope.step is not (None if original[14] is None else original[14]())
            or scope.backend_method is not original[15]
            or scope.training is not False or scope.plan is not original[16]() or scope.config is not original[17]()
            or scope.connected_target is not(None if original[18]is None else original[18]())
            or scope.module_prefix!=original[19]or scope.prototype_path!=original[20]):
        raise TypeError("Basic growth lost its exact private original scope/request custody")
    return scope


def require_basic_brain_growth_request(scope, request):
    require_basic_brain_growth(scope).require_active()
    if scope.pending_request is not request or not scope.busy or scope.cursor >= len(scope.requests) or scope.requests[scope.cursor] is not request:
        raise RuntimeError("Basic growth view has no actual next ordinary-constructor request")
    source = scope.sources[scope.cursor]
    origin = _SOURCE_ORIGINS.get(source)
    if origin is None or origin[0]() is not scope:
        raise TypeError("Basic actual growth request has another original birth Source")
    return source


def require_basic_brain_growth_birth(source, owner):
    if type(source) is not BasicBrainGrowthBirth or source not in _BIRTHS or source.scope.restore_source is not None:
        raise TypeError("Basic growth birth is not this actual original fresh source")
    source.bind(owner); return source


def require_basic_brain_growth_deferred(source, owner):
    if type(source) is not BasicBrainGrowthBirth or source not in _BIRTHS or source.scope.restore_source is None:
        raise TypeError("Basic saved growth has no genuine selected-file deferred issuer")
    source.bind(owner); return source


def require_basic_brain_growth_source_custody(source, scope):
    """Cleanup/pending identity only, never a Source/constructor grant.

    A real constructor may bind before returning or publishing every mirror.
    Preserve that exact original owner, but refuse a replaced public pointer
    before touching ANY original Root pin, claim, namespace or bytes.
    """
    from .basic_packed_owner import BasicPackedOwner
    require_basic_brain_growth(scope)
    original = _SOURCE_ORIGINS.get(source)
    if (type(source) is not BasicBrainGrowthBirth or source not in _BIRTHS or original is None
            or original[0]() is not scope or source.scope is not scope or source.domain is not scope.domain
            or source not in scope.sources or source.request is not original[1] or source.recipe is not original[2]
            or source.declaration is not original[3] or source.gain_declaration is not original[4]
            or source.table_declaration is not original[5]):
        raise BasicSourceIntegrityError("Basic append cleanup lost its exact original birth/role custody")
    reference = _BOUND_OWNERS.get(source)
    owner = None if reference is None else reference()
    if source.owner is not None and source.owner is not owner:
        raise BasicSourceIntegrityError("Basic append public owner was replaced after its original pre-quota bind")
    if owner is None:
        if reference is not None: raise RuntimeError("Basic bound append owner retired before its own exact cleanup")
        return None
    declaration = original[3]
    if (type(owner) is not BasicPackedOwner or owner.layout is not declaration.layout
            or owner.owner_id != declaration.qualified_name or owner._policy is not scope.domain.policy
            or owner._pager is not scope.domain.pager
            or scope.snapshot is not None and any(actual is owner for _name, actual in scope.snapshot.owners)):
        raise BasicSourceIntegrityError("Basic append cleanup refuses an original/foreign canonical owner")
    return owner


class BasicBrainGrowthBirth:
    def __init__(self, key, scope, request, recipe):
        if key is not _KEY: raise TypeError("Basic growth birth has no public issuer")
        self.scope, self.domain, self.request, self.recipe = scope, scope.domain, request, recipe
        self.declaration = recipe.declaration
        self.gain_declaration = request.declaration if request.kind == "rms" else None
        self.table_declaration = gain_leaf(request.declaration) if request.kind == "rms" else None
        self.owner, self.complete, self.registered, self.retirement_actor = None, False, False, None
        self.filling, self.closed = False, False
        _BIRTHS.add(self)
        _SOURCE_ORIGINS[self] = weakref.ref(scope), request, recipe, self.declaration, self.gain_declaration, self.table_declaration
    def bind(self, owner):
        scope = require_basic_brain_growth(self.scope); scope.require_active()
        from .native_core_paging import current_native_core_pager
        original = _SOURCE_ORIGINS.get(self)
        from .basic_packed_owner import BasicPackedOwner
        if (original is None or original[0]() is not scope or self.request is not original[1] or self.recipe is not original[2]
                or self.declaration is not original[3] or self.gain_declaration is not original[4] or self.table_declaration is not original[5]
                or type(owner) is not BasicPackedOwner or self.closed or scope.pending_request is not self.request or current_native_core_pager() is not self.domain.pager
                or owner.layout is not self.declaration.layout or owner.owner_id != self.declaration.qualified_name
                or owner._policy is not self.domain.policy or owner._pager is not self.domain.pager
                or bool(owner._native_loading_checkpoint) != (scope.restore_source is not None)):
            raise BasicSourceIntegrityError("Basic actual growth source changed its original owner/role/geometry")
        reference = _BOUND_OWNERS.get(self)
        if reference is None:
            if self.owner is not None: raise BasicSourceIntegrityError("Basic append has an unissued public owner pointer")
            _BOUND_OWNERS[self] = weakref.ref(owner)  # BEFORE public mirror stores/first actual quota.
        elif reference() is not owner:
            raise BasicSourceIntegrityError("Basic append cannot replace its actual first bound constructor owner")
        if self.owner is None:
            self.owner = owner
            self.domain._children.append(owner)  # Original custody BEFORE any owner admission.
        elif self.owner is not owner: raise RuntimeError("Basic growth source cannot initialize another owner")
        scope.verify_family(verify_bytes=not self.filling)
        return self
    def require(self, owner): return self.bind(owner)
    def _trits(self, count, *, bias=False):
        level = self.recipe.bias_initial_level if bias else self.recipe.weight_initial_level
        route = self.request.module_path == self.scope.prototype_path
        for start in range(0, count, 128):
            self.require(self.owner); take = min(128, count - start)
            if level is not None: values = repeat(level, take)
            elif route:
                prototype = self.scope.prototype[start:start + take]
                values = torch.where(prototype.abs() >= self.scope.threshold, prototype.sign(), torch.zeros_like(prototype)).to(torch.int8).tolist()
            else:
                generator = self.scope._trial_generator()
                drawn = torch.randint(0, 3, (take,), dtype=torch.int8, device="cpu", generator=generator)
                self.scope.trial_expected = self.scope.step.trial_rng_state()
                values = (value - 1 for value in drawn.tolist())
            yield from values
    def fill(self, owner):
        if self.scope.restore_source is not None: raise RuntimeError("Deferred growth cannot synthesize learned bytes")
        self.require(owner); self.filling = True
        try:
            streams = [("_basic_codes", "_basic_scales_le", owner.layout.weights)]
            if owner.layout.bias_stream is not None: streams.append(("_basic_bias_codes", "_basic_bias_scales_le", owner.layout.bias_stream))
            bindings = owner._inventory(), owner._metadata(); result = []
            for codes, scales, spec in streams:
                for name, chunks in ((codes, iter_pack_trits(self._trits(spec.count, bias=codes == "_basic_bias_codes"), spec.count, chunk_bytes=65536)),
                        (scales, iter_pack_shared_scale(self.declaration.shared_scale, spec.groups, chunk_bytes=65536))):
                    target = owner._buffers[name]; offset, digest = 0, hashlib.sha256()
                    for chunk in chunks:
                        self.require(owner)
                        if (owner._inventory(), owner._metadata()) != bindings: raise BasicSourceIntegrityError("Basic growth target closure changed")
                        digest.update(chunk); owner._require_window(); owner._window[:len(chunk)] = chunk
                        with torch.no_grad(): target[offset:offset + len(chunk)].copy_(owner._window_tensor[:len(chunk)])
                        offset += len(chunk)
                    if offset != target.numel() or owner._digest(target) != digest.digest():
                        raise BasicSourceIntegrityError("Basic growth canonical stream differs from original generated trits/scales")
                    result.append((name, digest.digest()))
            return tuple(result)
        finally: self.filling = False
    def finish(self, owner): self.require(owner); self.complete = True
    def close(self):
        self.closed = True
        _SOURCE_ORIGINS.pop(self, None)


class _GrowthConstructor:
    def __init__(self, scope): self.scope = scope
    def construct(self, native_type, arguments, keywords):
        from . import model
        from .basic_brain_factory import _arguments
        from .basic_native_factory import construct_basic_brain_growth_view
        scope = self.scope; scope.require_active()
        if scope.busy or scope.cursor >= len(scope.requests): raise RuntimeError("Basic growth constructor queue cannot reenter/append")
        request = scope.requests[scope.cursor]
        if native_type is model.RMSNorm and request.kind == "rms":
            values = _arguments(arguments, keywords, ("dimensions",), ("dimensions", "eps"))
            if (type(values.get("dimensions")) is not int or values["dimensions"] != request.declaration.dimensions
                    or values.get("eps", 1e-6) != request.declaration.eps):
                raise ValueError("Basic actual grown RMS constructor changed its original declaration")
        elif native_type is model.PackedAdaptiveBitLinear and request.kind == "linear":
            values = _arguments(arguments, keywords, ("in_features", "out_features", "bias"),
                ("in_features", "out_features", "bias", "scale", "online_learning_rate"))
            declaration = request.declaration
            scale = values.get("scale", math.sqrt(3. / (declaration.layout.rows + declaration.layout.columns)))
            if (type(values.get("in_features")) is not int or type(values.get("out_features")) is not int
                    or (values["in_features"], values["out_features"], values.get("bias", False)) !=
                        (declaration.layout.columns, declaration.layout.rows, False)
                    or struct.pack("<e", scale) != struct.pack("<e", declaration.shared_scale)
                    or values.get("online_learning_rate", 1.) != 1.):
                raise ValueError("Basic actual grown linear changed original shape/scale/bias")
        else: raise TypeError("Basic growth refuses any unplanned learned family before allocation")
        scope.busy, scope.pending_request = True, request
        try:
            result = construct_basic_brain_growth_view(scope, request)
            result.eval()
            scope.verify_family(verify_bytes=True)
            source = scope.sources[scope.cursor]
            scope.seal_returned(source)
            scope.cursor += 1
            _CURSORS[scope] = scope.cursor
            return result
        finally: scope.busy, scope.pending_request = False, None


class BasicBrainGrowthScope:
    def __init__(self, key, domain, entry, *, batch=None, restore_source=None, prototype=None, connected_target=None):
        if key is not _KEY: raise TypeError("Basic growth scopes require their actual operation/source")
        from .basic_native_factory import basic_brain_binding
        brain, self.plan = basic_brain_binding(domain)
        self.connected_target=connected_target
        if connected_target is None:
            decoder,config,prefix=brain.decoder,brain.config,""
        else:
            from .basic_connected_growth import require_basic_connected_growth_target
            current,binding,_forest_value=require_basic_connected_growth_target(connected_target.decoder,domain)
            if binding is not connected_target or binding.brain is not brain or current is not domain:
                raise TypeError("Basic7 growth scope requires its actual same-Root leaf binding")
            self.plan=connected_target.plan;decoder=connected_target.decoder;config=decoder.config;prefix=connected_target.prefix
        self.domain, self.decoder, self.brain, self.entry = domain, decoder, brain, entry
        self.config,self.module_prefix=config,prefix
        self.prototype_path=prefix+"decoder.expert_prototypes."+str(entry.first)if entry.kind=="expert"else None
        self.batch, self.restore_source, self.thread = batch, restore_source, threading.get_ident()
        self.snapshot = None if batch is None else batch.snapshot
        self.step = None if batch is None else batch.step
        if connected_target is None:self.requests, self.recipes, self.buffers = basic_growth_entry_recipe(self.plan, entry)
        else:
            from .basic_connected_growth import connected_growth_recipe
            self.requests,self.recipes,self.buffers=connected_growth_recipe(connected_target,entry)
        if restore_source is not None:
            # Reuse the ACTUAL selected Source's parsed declaration/layout
            # objects; matching numeric geometry is not an identity receipt.
            declarations = {declaration.qualified_name: declaration for declaration, _scale in restore_source.declarations}
            self.recipes = tuple(recipe._replace(declaration=declarations[recipe.declaration.qualified_name]) for recipe in self.recipes)
            self.requests = tuple(request._replace(declaration=recipe.declaration) if request.kind == "linear" else request
                for request, recipe in zip(self.requests, self.recipes))
        self.sources = []; self.modules = {}; self.event = None
        self.cursor, self.busy, self.pending_request, self.phase = 0, False, None, "preparing"
        self.training = False
        self.prototype_input, self.prototype, self.threshold, self.prototype_storage = prototype, None, None, None
        self.prototype_origin, self.trial_expected = None, None
        self.admission, self.retirement_actor = None, None
        self.family, self.before_layers = (), self.config.n_layers
        if entry.kind == "nap-expert" and entry.first > 0:
            ffn_index, level_index, _interval, _rank = entry.nap_memory
            from .nap_memory import NapMemoryLevel
            receiving = decoder.blocks[ffn_index].feed_forward.nap_levels[level_index]
            if type(receiving) is not NapMemoryLevel or len(receiving.experts) != entry.first:
                raise ValueError("Basic Nap activation has another actual receiving-memory frontier")
            receiving.active_indices()
            previous_mask = receiving.active_experts
            _NAP_ACTIVATIONS[self] = (receiving, previous_mask,
                None if previous_mask is None else (*previous_mask, entry.first))
        self.backend = _GrowthConstructor(self)
        self.backend_method = _GrowthConstructor.construct
        self.methods = tuple((name, getattr(type(self), name)) for name in
            ("require_active", "verify_family", "seal_returned", "build", "install", "publish", "detach", "close", "_trial_generator"))
        for request, recipe in zip(self.requests, self.recipes):
            self.sources.append(BasicBrainGrowthBirth(_KEY, self, request, recipe))
        if self.decoder.training is not False:
            raise RuntimeError("Basic objective learning uses its genuine Step, not unsupported generic train(True)")
        self.family = tuple((owner, owner._metadata(), owner._canonical_state, owner._canonical_digest)
            for owner in domain._children if owner._canonical_digest is not None)
        if prototype is not None:
            if (type(prototype) is not torch.Tensor or prototype.device.type != "cpu" or prototype.dtype != torch.float32
                    or prototype.numel() != dict(self.plan.shape)["dModel"] or not prototype.is_contiguous()):
                raise ValueError("Basic expert prototype must be actual contiguous CPU F32 decoder-width activity")
            self.prototype_origin = _tensor_binding(prototype), domain._children[0]._digest(prototype)
        if self.step is not None: self.trial_expected = self.step.trial_rng_state()
        if connected_target is not None:
            from .basic_connected_growth import connected_growth_scope_prepare
            connected_growth_scope_prepare(self)
        # Everything above is metadata/previously-admitted bounded DATA only.
        # A rejected constructor has no global strong Source->scope cycle.
        # Actual admission starts only after this initializer RETURNS and the
        # enclosing real batch has retained this exact scope.
        try:
            _SCOPES.add(self); _CUSTODY.add(self)
            _SCOPE_ORIGINS[self] = (weakref.ref(domain), weakref.ref(self.decoder), entry, self.requests, self.recipes,
                self.buffers, id(self.sources), self.thread, None if restore_source is None else weakref.ref(restore_source),
                self.methods, weakref.ref(self.backend), tuple(weakref.ref(source) for source in self.sources),
                None if batch is None else weakref.ref(batch), None if self.snapshot is None else weakref.ref(self.snapshot),
                None if self.step is None else weakref.ref(self.step), self.backend_method,weakref.ref(self.plan),weakref.ref(self.config),
                None if connected_target is None else weakref.ref(connected_target),self.module_prefix,self.prototype_path)
            _CURSORS[self], _FAMILIES[self] = 0, self.family
            from .basic_brain_factory import _config_stamp
            _HEADERS[self] = (weakref.ref(self.config), _config_stamp(self.config), self.before_layers,
                tuple((name, getattr(self.decoder, name), getattr(self.decoder, name)._modules,
                    tuple(getattr(self.decoder, name)._modules.items())) for name in ("blocks", "experts", "expert_prototypes")),
                None if prototype is None else (weakref.ref(prototype), self.prototype_origin))
        except BaseException:
            # No admission/native child/returned scope exists yet. Retract
            # only this metadata publication; never invent cleanup flags or
            # discard an unknown RAM/canonical fate.
            _SCOPES.discard(self);_CUSTODY.discard(self);_SCOPE_ORIGINS.pop(self,None)
            _CURSORS.pop(self,None);_FAMILIES.pop(self,None);_HEADERS.pop(self,None)
            _NAP_ACTIVATIONS.pop(self, None)
            if connected_target is not None:
                from .basic_connected_growth import connected_growth_scope_closed
                connected_growth_scope_closed(self)
            raise
    def require_active(self):
        require_basic_brain_growth(self)
        if _CURRENT.get() is not self or _scope_forest(self)["pending"] is not self or self.phase not in ("preparing", "constructing", "installing", "publishing"):
            raise RuntimeError("Basic append lacks its exact original lexical constructor scope")
        activation = _NAP_ACTIVATIONS.get(self)
        if activation is not None and activation[0].active_experts != activation[2 if self in _NAP_ACTIVATED else 1]:
            raise BasicSourceIntegrityError("Basic Nap growth changed its original receiving-memory active mask")
        for name, method in self.methods:
            bound = getattr(self, name)
            if getattr(bound, "__self__", None) is not self or getattr(bound, "__func__", None) is not method:
                raise BasicSourceIntegrityError("Basic growth original source method was rebound during admission")
        method = self.backend.construct
        if (self.backend.scope is not self or getattr(method, "__self__", None) is not self.backend
                or getattr(method, "__func__", None) is not self.backend_method):
            raise BasicSourceIntegrityError("Basic actual grown constructor target was replaced during admission")
        from .basic_brain_factory import _config_stamp
        config, stamp, before_layers, topology, prototype_original = _HEADERS[self]
        current = _config_stamp(self.config)
        allowed = stamp
        if self.entry.kind == "depth" and self.phase in ("installing", "publishing"):
            allowed = tuple((name, kind, self.entry.first + self.entry.count if name == "n_layers" else value)
                for name, kind, value in stamp)
        if (config() is not self.config or self.before_layers != before_layers or current not in (stamp, allowed)):
            raise BasicSourceIntegrityError("Basic growth callback changed its original current config/operation geometry")
        if prototype_original is not None and (prototype_original[0]() is not self.prototype_input
                or self.prototype_origin is not prototype_original[1]):
            raise BasicSourceIntegrityError("Basic growth changed its original prototype activity receipt")
        if self.phase in ("preparing", "constructing"):
            for name, container, mapping, items in topology:
                if (getattr(self.decoder, name) is not container or container._modules is not mapping
                        or tuple(mapping.items()) != items):
                    raise BasicSourceIntegrityError("Basic growth callback changed original module topology before publication")
        if self.restore_source is not None:
            from .basic_brain_restore import require_basic_brain_restore_guard
            require_basic_brain_restore_guard(self.restore_source, self.domain)
        elif (self.batch is None or self.batch.pending is not self or self.step is not self.snapshot._step
                or self.step._failed or self.step._closed or self.step._closing):
            raise RuntimeError("Basic append lost its same original live Step/Root beforeimage")
        return self
    def _trial_generator(self):
        if self.connected_target is None:return self.step.require_trial_generator()
        from .basic_connected_growth import connected_growth_trial_generator
        return connected_growth_trial_generator(self)
    def verify_family(self, *, verify_bytes=False):
        self.require_active()
        for owner, metadata, state, digest in self.family:
            if (owner._metadata() != metadata or owner._canonical_state is not state
                    or verify_bytes and owner._digests() != digest):
                raise BasicSourceIntegrityError("Basic growth callback changed an earlier original canonical owner")
        if self.prototype_origin is not None:
            binding, digest = self.prototype_origin
            if (_tensor_binding(self.prototype_input) != binding
                    or verify_bytes and self.domain._children[0]._digest(self.prototype_input) != digest):
                raise BasicSourceIntegrityError("Basic expert original prototype activity changed during admission")
        ready = _PROTOTYPES.get(self)
        if ready is not None:
            value, binding, digest, threshold = ready
            if (self.prototype is not value or _tensor_binding(value) != binding or self.threshold != threshold
                    or verify_bytes and self.domain._children[0]._digest(value) != digest):
                raise BasicSourceIntegrityError("Basic copied growth prototype/threshold changed in a later quota callback")
        if self.step is not None and not torch.equal(self.step.trial_rng_state(), self.trial_expected):
            raise BasicSourceIntegrityError("Basic growth callback advanced another private trial RNG frontier")
    def seal_returned(self, source):
        owner = source.owner
        if owner is None or source is not self.sources[self.cursor]:
            raise RuntimeError("Basic actual constructor omitted/replaced its next returned owner")
        if self.restore_source is None:
            if not source.complete or not source.registered:
                raise RuntimeError("Basic actual growth owner lacks complete initializer/registration RETURN")
            if any(actual is owner for actual, _metadata, _state, _sha in self.family):
                raise RuntimeError("Basic grown constructor cannot republish an earlier owner")
            self.family += ((owner, owner._metadata(), owner._canonical_state, owner._canonical_digest),)
            _FAMILIES[self] = self.family
    def build(self):
        from .basic_substrate import _Admission
        from .native_projection_construction import native_projection_construction
        from . import model
        self.require_active()
        if self.step is not None:
            from .basic_learning import reserve_basic_owner_append
            reserve_basic_owner_append(self.step, self)
        d, ff = dict(self.plan.shape)["dModel"], dict(self.plan.shape)["feedForward"]
        self.admission = _Admission(self.domain.policy)  # Pre-return custody BEFORE first quota.
        if self.step is not None: self.step._admitting = True
        fence = _Fence(tuple(value for owner, _metadata, _state, _sha in self.family for _name, value in owner._canonical())
            + (() if self.prototype_input is None else (self.prototype_input,)))
        fence.enter()
        try:
            extra=0
            if self.connected_target is not None:
                from .basic_connected_growth import connected_growth_view_reservation
                extra=connected_growth_view_reservation(self)
            self.admission.reserve(_safe_bytes(65536 + 4096 * len(self.recipes) + 32 * d
                + sum(math.prod(item.shape) * 4 for item in self.buffers)+extra), "Basic same-domain native growth activity/control")
            self.verify_family(verify_bytes=True)
        finally:
            fence.close()
            if self.step is not None: self.step._admitting = False
        with torch.no_grad():
            if self.entry.kind == "expert" and self.restore_source is None:
                self.prototype = (torch.randn((d,), dtype=torch.float32, generator=self._trial_generator())
                    if self.prototype_input is None else self.prototype_input.detach().reshape(-1).clone())
                self.prototype_storage = self.prototype.untyped_storage()._weak_ref()
                self.trial_expected = self.step.trial_rng_state()
                if not bool(torch.isfinite(self.prototype).all()): raise ValueError("Basic expert prototype must be finite")
                self.threshold = float((self.prototype.abs().mean() * .5).item())
                _PROTOTYPES[self] = (self.prototype, _tensor_binding(self.prototype),
                    self.domain._children[0]._digest(self.prototype), self.threshold)
            self.phase = "constructing"
            with self.domain.pager.construction(from_checkpoint=self.restore_source is not None), native_projection_construction(self.backend):
                if self.entry.kind == "nap-expert":
                    from .nap_memory import NapLowRankExpert, NapMemoryLevel, validate_update_intervals
                    ffn_index, level_index, interval, rank = self.entry.nap_memory
                    if ffn_index >= len(self.decoder.blocks) or rank > d:
                        raise ValueError("Basic Nap construction exceeds the actual existing native FFN")
                    ffn = self.decoder.blocks[ffn_index].feed_forward
                    if type(ffn) is not model.SwiGLU: raise TypeError("Basic Nap cannot replace a foreign FFN")
                    levels = ffn._modules.get("nap_levels")
                    count = 0 if levels is None else len(levels)
                    if level_index > count: raise ValueError("Basic Nap construction skipped a receiving level")
                    if level_index == count:
                        validate_update_intervals((*(() if levels is None else tuple(item.interval for item in levels)), interval))
                        if self.entry.first != 0: raise ValueError("Basic Nap new level must begin with its first expert")
                        receiving = NapMemoryLevel(d, rank, interval)
                    else:
                        receiving = levels[level_index]
                        if (receiving.width, receiving.rank, receiving.interval, len(receiving.experts), len(receiving.routes)) != (
                                d, rank, interval, self.entry.first, self.entry.first):
                            raise ValueError("Basic Nap construction changed an existing receiving-memory frontier")
                    expert = NapLowRankExpert(d, rank)
                    route = model.PackedAdaptiveBitLinear(d, 1, bias=False)
                    paths = basic_nap_entry_roots(self.entry, self.module_prefix + "decoder")
                    if self.entry.first == 0:
                        receiving.experts.append(expert); receiving.routes.append(route)
                        self.modules[paths[0]] = torch.nn.ModuleList([receiving]) if levels is None else receiving
                    else:
                        self.modules[paths[0]], self.modules[paths[1]] = expert, route
                elif self.entry.kind == "expert":
                    path = self.module_prefix+"decoder.experts." + str(self.entry.first)
                    self.modules[path] = model.TernaryExpert(d, max(16, ff // 2))
                    self.modules[self.module_prefix+"decoder.expert_prototypes." + str(self.entry.first)] = model.PackedAdaptiveBitLinear(
                        d, 1, scale=math.sqrt(3. / (2. * d)))
                else:
                    config = replace(self.plan.config, n_layers=dict(self.plan.shape)["layers"], max_seq_len=self.entry.context_tokens)
                    for index in range(self.entry.first, self.entry.first + self.entry.count):
                        self.modules[self.module_prefix+"decoder.blocks." + str(index)] = model.DecoderBlock(config)
                if self.cursor != len(self.requests): raise RuntimeError("Basic actual grown child omitted its planned leaves")
                for module in self.modules.values(): module.eval()
            self.verify_family(verify_bytes=True)
            self.event = _Event(_KEY, self)  # Actual returned modules, before any root-pointer store.
            from .basic_brain_controls import register_basic_brain_growth_controls
            register_basic_brain_growth_controls(self)
            if self.connected_target is not None:
                from .basic_connected_growth import connected_growth_scope_built
                connected_growth_scope_built(self)
            self.install()
    def install(self):
        self.require_active()
        if self.restore_source is None: _idle_operations(self.decoder)
        self.phase = "installing"
        for path, module in self.modules.items():
            parent_path, key = path.rsplit(".", 1)
            container = _root_module(self.domain._root, parent_path)
            previous = container._modules.get(key)
            if previous is not None and previous is not module: raise RuntimeError("Basic append refuses a foreign same-index module")
            container._modules[key] = module
        activation = _NAP_ACTIVATIONS.get(self)
        if activation is not None:
            receiving, previous_mask, next_mask = activation
            if receiving.active_experts != previous_mask:
                raise BasicSourceIntegrityError("Basic Nap active mask changed before original native append publication")
            receiving.active_experts = next_mask
            _NAP_ACTIVATED.add(self)
        for name, module in self.domain._root.named_modules():
            previous = self.domain._nodes.get(name)
            if previous is not None and previous is not module: raise RuntimeError("Basic append changed an original named node")
            self.domain._nodes[name] = module
        self.domain.pager.bind_names((("", self.domain._root),))
        forest = _scope_forest(self)
        if self.event not in forest["events"]: forest["events"] += (self.event,)
        if self.entry.kind == "depth": self.config.n_layers = self.entry.first + self.entry.count
        if self.connected_target is not None:
            from .basic_connected_growth import connected_growth_scope_installed
            connected_growth_scope_installed(self)
        elif self.batch is not None: self.batch.expected = forest["events"]
        self.phase = "publishing"
    def publish(self):
        self.require_active()
        if self.restore_source is not None:
            self.phase = "published"; return
        self.snapshot._require_current(verify_bytes=True)
        self.step.phase = "applying"
        self.snapshot.install_rng_after(self.step, self.step.trial_rng_state())
        from .basic_batch_snapshot import _rng_sha
        head = (self.domain._learning_head[0] + 1, tuple((name, owner._canonical_state)
            for name, owner in self.domain._owners.items()), _rng_sha(self.snapshot._rng_after,self.domain))
        self.snapshot.publish_local(self.step, head)
        receipt = self.snapshot._publication.growth_receipt
        self.snapshot._publication.close_growth_prefix(receipt)
        self.snapshot._publication = None
        self.snapshot.phase, self.step.phase, self.phase = "learning", "collecting", "published"
    def detach(self, actor):
        require_basic_brain_growth_retirement(self, actor)
        self.retirement_actor, self.phase = actor, "retiring"
        activation = _NAP_ACTIVATIONS.get(self)
        if activation is not None:
            receiving, previous_mask, next_mask = activation
            if receiving.active_experts not in (previous_mask, next_mask):
                raise BasicSourceIntegrityError("Basic Nap OLD refuses a foreign receiving-memory mask")
            receiving.active_experts = previous_mask
            _NAP_ACTIVATED.discard(self)
        from .basic_brain_controls import retire_basic_brain_growth_controls
        retire_basic_brain_growth_controls(self, actor)
        forest = _scope_forest(self)
        forest["events"] = tuple(event for event in forest["events"] if event is not self.event)
        for path, module in reversed(tuple(self.modules.items())):
            parent_path, key = path.rsplit(".", 1); container = _root_module(self.domain._root, parent_path)
            actual = container._modules.get(key)
            if actual is module: container._modules.pop(key)
            elif actual is not None: raise RuntimeError("Basic OLD append cleanup refuses a foreign child")
        # Remove only our now-detached structural nodes BEFORE any canonical
        # close callback. Remaining actual owners still have the pending-
        # source witness until the common exact owner retirement ACKs.
        from .basic_packed_owner import BasicPackedOwner
        for path, module in reversed(tuple(self.modules.items())):
            for child_path, child in module.named_modules():
                if type(child) is BasicPackedOwner: continue
                name = path + ("." + child_path if child_path else "")
                actual = self.domain._nodes.get(name)
                if actual is child: self.domain._nodes.pop(name)
                elif actual is not None: raise RuntimeError("Basic OLD structural cleanup refuses a foreign node")
        from .basic_native_factory import retire_basic_brain_growth_owner
        if self.connected_target is not None:
            from .basic_connected_growth import connected_growth_scope_detaching
            connected_growth_scope_detaching(self)
        for source in reversed(self.sources): retire_basic_brain_growth_owner(self, source, actor)
        for path, module in reversed(tuple(self.modules.items())):
            for child_path, child in module.named_modules():
                name = path + ("." + child_path if child_path else "")
                actual = self.domain._nodes.get(name)
                if actual is child: self.domain._nodes.pop(name)
                elif actual is not None: raise RuntimeError("Basic OLD named-node cleanup refuses a foreign child")
        if self.entry.kind == "depth":
            if self.config.n_layers not in (self.before_layers, self.entry.first + self.entry.count):
                raise RuntimeError("Basic OLD topology cleanup refuses a foreign current layer count")
            self.config.n_layers = self.before_layers
        if self.connected_target is not None:
            from .basic_connected_growth import connected_growth_scope_detached
            connected_growth_scope_detached(self)
        else:self.batch.expected = forest["events"]
        self.phase = "retired"
    def close(self):
        if self in _CLOSED_SCOPES:
            _finish_growth_scope_close(self)
            return
        if self.phase not in ("published", "retired"): raise BasicOwnerCleanupPending(self, RuntimeError("Basic growth retains its actual original unresolved fate"))
        if self.batch is not None and self.snapshot._fate is None:
            require_basic_brain_growth_retirement(self, self.retirement_actor)
        for source in self.sources: source.close()
        self.prototype = self.prototype_input = self.prototype_origin = None
        _PROTOTYPES.pop(self, None)
        if self.phase == "retired" and self.admission is not None:
            if self.event is not None:
                _drop_event_buffers(self.event); _retire_event_metadata(self.event)
            else:
                if self.prototype_storage is not None:
                    if not torch.UntypedStorage._expired(self.prototype_storage):
                        raise BasicOwnerCleanupPending(self, RuntimeError("Basic failed growth prototype remains actually aliased"))
                    torch.UntypedStorage._free_weak_ref(self.prototype_storage); self.prototype_storage = None
                self.admission.close()
            self.admission = None
        # Actual child/metadata release ACK precedes this private terminal
        # receipt. A lost final unlink ACK can retry only the mirror cleanup,
        # without repeating owner/lease retirement or granting a new fate.
        _CLOSED_SCOPES.add(self)
        _finish_growth_scope_close(self)


def _finish_growth_scope_close(scope):
    if scope not in _CLOSED_SCOPES: raise TypeError("Basic growth has no actual completed cleanup receipt")
    if scope.connected_target is not None:
        from .basic_connected_growth import connected_growth_scope_closed
        connected_growth_scope_closed(scope)
    scope.sources.clear(); scope.family = (); scope.modules.clear(); scope.trial_expected = None
    scope.batch = scope.snapshot = scope.step = None
    _CUSTODY.discard(scope); _SCOPE_ORIGINS.pop(scope, None); _CURSORS.pop(scope, None); _FAMILIES.pop(scope, None); _HEADERS.pop(scope, None); _PROTOTYPES.pop(scope, None)
    _NAP_ACTIVATIONS.pop(scope, None); _NAP_ACTIVATED.discard(scope)


def _scope_forest(scope):
    if scope.connected_target is None:return _forest(scope.domain)
    from .basic_connected_growth import connected_growth_scope_forest
    return connected_growth_scope_forest(scope)


def _issue_connected_growth_scope(domain,binding,entry,batch,prototype):
    from .basic_connected_growth import require_basic_connected_growth_target,require_basic_connected_growth_batch
    current,actual,_forest_value=require_basic_connected_growth_target(binding.decoder,domain)
    if current is not domain or actual is not binding:raise TypeError("Basic7 growth cannot issue a proxy leaf scope")
    require_basic_connected_growth_batch(batch)
    return BasicBrainGrowthScope(_KEY,domain,entry,batch=batch,prototype=prototype,connected_target=binding)


class BasicBrainGrowthReceipt:
    def __init__(self, key, batch, publication, head):
        if key is not _KEY: raise TypeError("Basic growth receipts have no caller issuer")
        self.batch, self.publication, self.head, self.token = batch, publication, head, batch.snapshot.source_token
        _RECEIPTS.add(self)
    def require(self, snapshot):
        if (self not in _RECEIPTS or self.batch.snapshot is not snapshot or self.token is not snapshot.source_token
                or snapshot._prefix_receipt is not self or self.head is not snapshot._local_head
                or self.head is not snapshot.domain._learning_head):
            raise BasicSourceIntegrityError("Basic growth prefix lost its exact same Root lineage")
        return self


def require_basic_brain_growth_receipt(value, snapshot):
    if type(value) is not BasicBrainGrowthReceipt: raise TypeError("Basic growth has another prefix issuer")
    return value.require(snapshot)


class BasicBrainGrowthBatch:
    def __init__(self, key, snapshot):
        if key is not _KEY: raise TypeError("Basic growth batch requires the original snapshot issuer")
        self.snapshot, self.domain, self.thread = snapshot, snapshot.domain, threading.get_ident()
        self.before = self.expected = _forest(self.domain)["events"]
        self.original_owners = self.current_owners = tuple(self.domain._owners.items())
        self.pending, self.last, self.closed, self.phase = None, None, False, "collecting"
        self.appended, self.images, self.byte_count = [], (), 0
        _BATCHES.add(self); _CUSTODY.add(self); snapshot._growth = self
    @property
    def step(self): return self.snapshot._step
    def require(self, *, verify_bytes=False):
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(self.snapshot, self.domain)
        if (self not in _BATCHES or self.snapshot._growth is not self or self.closed or threading.get_ident() != self.thread
                or _forest(self.domain)["events"] is not self.expected):
            raise BasicSourceIntegrityError("Basic decoder topology changed outside its actual growth participant")
        if verify_bytes and self.pending is not None and _CURRENT.get() is self.pending:
            self.pending.verify_family(verify_bytes=True)
        return self
    def require_cleanup_current(self, *, verify_bytes=False):
        if self.closed and self.snapshot._fate is None: raise RuntimeError("Basic growth cleanup lacks known original fate")
        if threading.get_ident() != self.thread or _forest(self.domain)["events"] is not self.expected:
            raise BasicSourceIntegrityError("Basic growth final cleanup changed its actual topology")
        return self
    @contextmanager
    def callback(self):
        self.require(verify_bytes=True)
        yield
        self.require(verify_bytes=True)
    def current_inventory(self): return self.current_owners
    def image_entries(self): return ()
    def add_ram_images(self): pass
    def disk_tensors(self): return {}
    def saved_activity(self): return {}
    def note_restored_activity(self, owner, key, target, digest): return False
    def restore_activity(self, reader): return None
    def require_original(self, step):
        if step is not self.step or step.source_token is not self.snapshot.source_token:
            raise TypeError("Basic growth borrowed another actual Step")
        self.require()
    def publication_before(self, step):
        self.require_original(step)
        return self.domain._learning_head, self.domain._expected_rng, self.snapshot._rng_after, self.snapshot._rng_after_binding
    def prepare_head(self, publication, head):
        from .basic_batch_snapshot import _PUBLICATIONS
        if (publication not in _PUBLICATIONS or publication.source is not self.snapshot or publication.step is not self.step
                or publication is not self.snapshot._publication or head[0] != publication.before_head[0] + 1):
            raise TypeError("Basic growth cannot issue another original publication frontier")
        return BasicBrainGrowthReceipt(_KEY, self, publication, head)
    def acknowledge_head(self, publication, receipt):
        if (type(receipt) is not BasicBrainGrowthReceipt or receipt.batch is not self or receipt.publication is not publication
                or receipt.head is not publication.head or self.domain._learning_head is not receipt.head):
            raise BasicSourceIntegrityError("Basic growth lost its pre-issued actual local head")
        self.last = receipt; self.snapshot._prefix_receipt = receipt
    def require_prefix(self, publication, receipt):
        receipt.require(self.snapshot)
        if receipt.publication is not publication or any(not tx._closed for tx, _token in self.step._proposals):
            raise RuntimeError("Basic growth prefix still retains actual derivative children")
    def verify_outer_head(self, head):
        self.require(verify_bytes=True)
        if self.snapshot._prefix_receipt is None: return False
        self.snapshot._require_prefix_frontier()
        return head is self.snapshot._local_head and head is self.domain._learning_head
    def is_original(self): return not self.appended and self.expected is self.before and self.last is None
    def abort_partial_appends(self, actor):
        for scope in reversed(self.appended):
            if scope.phase not in ("published", "retired"): scope.detach(actor)
    def restore_appended(self, actor):
        for scope in reversed(self.appended):
            if scope.phase != "retired": scope.detach(actor)
            elif scope not in _CLOSED_SCOPES:
                # A local suffix may have finished its owner detach but
                # retained a real metadata release ACK. The SAME Root OLD
                # takes over only through the closed previous-actor witness.
                require_basic_brain_growth_retirement(scope, actor)
                scope.retirement_actor = actor
        self.current_owners = tuple(self.domain._owners.items())
    def finish_restore(self, actor):
        from .basic_batch_snapshot import _RESTORES
        if actor not in _RESTORES or self.snapshot._restoration is not actor:
            raise TypeError("Basic growth finish has no original OLD restoration actor")
        for scope in self.appended: scope.close()
        self.appended.clear(); self.pending = self.last = None; self.expected = self.before
        _forest(self.domain)["pending"] = None
        self.phase = "restored"
    def close(self):
        if self.closed: return
        if self.snapshot._fate is None: raise BasicOwnerCleanupPending(self, RuntimeError("Basic growth awaits its enclosing original Root fate"))
        if self.snapshot._fate == "aborted" and any(scope.phase != "retired" for scope in self.appended):
            raise RuntimeError("Basic original OLD fate still retains appended decoder children")
        for scope in self.appended: scope.close()
        self.appended.clear(); self.pending = self.last = None; self.closed = True
        _CUSTODY.discard(self)


class _SlowGrowth:
    """Metadata custody for one real slow-entry suffix, not a Root/Source."""
    def __init__(self, key, actor, batch):
        if key is not _KEY: raise TypeError("Basic slow growth has no caller issuer")
        forest = _forest(actor.domain)
        self.actor, self.batch = weakref.ref(actor), batch
        self.domain, self.snapshot, self.step = actor.domain, actor.snapshot, actor.step
        self.thread, self.layers, self.last = threading.get_ident(), actor.brain.config.n_layers, batch.last
        self.events, self.scopes = forest["events"], tuple(batch.appended)
        self.owners = tuple(actor.domain._owners.items())
        self.containers = tuple((name, getattr(actor.brain.decoder, name), getattr(actor.brain.decoder, name)._modules,
            tuple(getattr(actor.brain.decoder, name)._modules.items())) for name in ("blocks", "experts", "expert_prototypes"))
        self.appended_id, self.suffix = id(batch.appended), None
        _SLOW_RECORDS.add(self)
        # Registry witnesses are weak: no global value -> Root/Step -> actor
        # -> record key cycle survives the real terminal cleanup ACK.
        _SLOW_ORIGINS[self] = (self.actor, weakref.ref(batch), weakref.ref(self.domain), weakref.ref(self.snapshot),
            weakref.ref(self.step), self.thread, self.layers, None if self.last is None else weakref.ref(self.last),
            id(self.events), tuple(weakref.ref(item) for item in self.events), id(self.scopes), tuple(weakref.ref(item) for item in self.scopes),
            id(self.owners), tuple((name, weakref.ref(owner)) for name, owner in self.owners), id(self.containers),
            tuple((name, weakref.ref(container), id(mapping), tuple((key, weakref.ref(child)) for key, child in items))
                for name, container, mapping, items in self.containers), self.appended_id)
        _SLOW_PHASES[self], _SLOW_CURSORS[self] = "captured", 0


def _slow_growth_identity(actor):
    record = getattr(actor, "growth", None)
    if type(record) is not _SlowGrowth or record not in _SLOW_RECORDS:
        raise TypeError("Basic slow growth lost its privately issued original capture")
    terminal = _SLOW_TERMINALS.get(record)
    origin = _SLOW_ORIGINS.get(record)
    reference = terminal[0] if terminal is not None else None if origin is None else origin[0]
    if reference is None or record.actor is not reference or reference() is not actor:
        raise BasicSourceIntegrityError("Basic slow growth has another original actor witness")
    return record, terminal, origin


def _slow_growth(actor):
    record, terminal, origin = _slow_growth_identity(actor)
    if terminal is not None: return record
    if (origin is None or origin[0]() is not actor or record.batch is not origin[1]() or record.domain is not origin[2]()
            or record.snapshot is not origin[3]() or record.step is not origin[4]() or record.thread != origin[5]
            or threading.get_ident() != record.thread or record.layers != origin[6]
            or record.last is not (None if origin[7] is None else origin[7]())
            or id(record.events) != origin[8] or record.events != tuple(reference() for reference in origin[9])
            or id(record.scopes) != origin[10] or record.scopes != tuple(reference() for reference in origin[11])
            or id(record.owners) != origin[12] or record.owners != tuple((name, reference()) for name, reference in origin[13])
            or id(record.containers) != origin[14] or record.appended_id != origin[16]
            or id(record.batch.appended) != record.appended_id or record.snapshot._growth is not record.batch
            or actor.step is not record.step or actor.snapshot is not record.snapshot or actor.domain is not record.domain):
        raise BasicSourceIntegrityError("Basic slow growth changed its original Step/frontier capture")
    for captured, original in zip(record.containers, origin[15]):
        name, container, mapping, items = captured
        if (name != original[0] or container is not original[1]() or id(mapping) != original[2]
                or items != tuple((key, reference()) for key, reference in original[3])
                or getattr(actor.brain.decoder, name) is not container or container._modules is not mapping):
            raise BasicSourceIntegrityError("Basic slow growth replaced a captured module-list container")
    if len(record.containers) != len(origin[15]): raise BasicSourceIntegrityError("Basic slow growth changed its container inventory")
    if tuple(record.batch.appended[:len(record.scopes)]) != record.scopes:
        raise BasicSourceIntegrityError("Basic slow cleanup cannot rewind growth before slow entry")
    if tuple(record.domain._owners.items())[:len(record.owners)] != record.owners:
        raise BasicSourceIntegrityError("Basic slow cleanup changed an earlier fast/original owner frontier")
    for _name, _container, mapping, items in record.containers:
        if tuple(mapping.items())[:len(items)] != items:
            raise BasicSourceIntegrityError("Basic slow cleanup changed an earlier expert/depth child")
    return record


def capture_basic_brain_growth_slow(actor):
    from .basic_connected_growth import basic_connected_growth_domain,capture_basic_connected_growth_slow
    if basic_connected_growth_domain(actor.domain):return capture_basic_connected_growth_slow(actor)
    from .basic_slow_subphase import require_basic_slow_capture
    require_basic_slow_capture(actor, actor.snapshot)
    if actor.domain not in _FORESTS: return None
    if getattr(actor, "growth", None) is not None: raise RuntimeError("Basic slow growth was captured twice")
    batch, forest = actor.snapshot._growth, _forest(actor.domain)
    if (type(batch) is not BasicBrainGrowthBatch or batch not in _BATCHES or batch.step is not actor.step
            or batch.pending is not None or forest["pending"] is not None or _CURRENT.get() is not None):
        raise RuntimeError("Basic slow entry cannot capture an unfinished growth constructor")
    batch.require()
    record = _SlowGrowth(_KEY, actor, batch)
    actor.growth = record  # Actual actor custody BEFORE return/any later quota.
    _CUSTODY.add(record)
    return record


def _slow_suffix(record):
    suffix = tuple(record.batch.appended[len(record.scopes):])
    frozen = _SLOW_SUFFIXES.get(record)
    if frozen is not None:
        if record.suffix != tuple(reference() for reference in frozen):
            raise BasicSourceIntegrityError("Basic slow rejection changed its original frozen growth suffix")
        return record.suffix
    for scope in suffix:
        _require_slow_scope(record, scope)
        if any(require_basic_brain_growth_source_custody(source, scope) is owner
                for source in scope.sources for _name, owner in record.owners):
            raise BasicSourceIntegrityError("Basic slow rejection refuses an earlier original/fast owner")
    return suffix


def _require_slow_scope(record, scope):
    require_basic_brain_growth(scope)
    if scope.batch is not record.batch or scope.snapshot is not record.snapshot or scope.step is not record.step:
        raise BasicSourceIntegrityError("Basic slow growth has another append/Step issuer")
    if scope.entry.kind == "nap-expert":
        paths = basic_nap_entry_roots(scope.entry)
    elif scope.entry.kind == "expert":
        paths = ("decoder.experts." + str(scope.entry.first), "decoder.expert_prototypes." + str(scope.entry.first))
    else:
        paths = tuple("decoder.blocks." + str(index) for index in range(scope.entry.first, scope.entry.first + scope.entry.count))
    earlier = {"decoder." + name + "." + key for name, _container, _mapping, items in record.containers for key, _child in items}
    if any(path in earlier for path in paths) or any(path not in paths for path in scope.modules):
        raise BasicSourceIntegrityError("Basic slow retirement refuses a pre-entry/foreign module path")
    if scope.event is not None:
        event = _require_event(scope.event)
        if (event.entry is not scope.entry or event.buffers is not scope.buffers
                or tuple(scope.modules.items()) != tuple((path, reference()) for path, reference in event.roots)
                or tuple(path for path, _reference in event.roots) != paths):
            raise BasicSourceIntegrityError("Basic slow retirement lost its actual child-constructor RETURN roots")
    else:
        # A constructor that has not issued its event cannot have installed
        # ANY root. Partial born owners retain their independent bind witness.
        for path in paths:
            parent, key = path.rsplit(".", 1)
            if getattr(scope.decoder, parent.split(".")[-1])._modules.get(key) is not None:
                raise BasicSourceIntegrityError("Basic partial slow constructor cannot retire an installed/earlier child")
    return scope


def require_basic_brain_growth_slow_owner(actor, owner):
    """Recognize only an actual post-capture birth; not a write/Source grant."""
    from .basic_connected_growth import basic_connected_growth_domain,require_basic_connected_growth_slow_owner
    if basic_connected_growth_domain(actor.domain):return require_basic_connected_growth_slow_owner(actor,owner)
    from .basic_slow_subphase import require_basic_slow_subphase, basic_slow_subphase_mutation_entry
    require_basic_slow_subphase(actor, step=actor.step, snapshot=actor.snapshot)
    basic_slow_subphase_mutation_entry(actor.step)
    record = _slow_growth(actor)
    if record in _SLOW_TERMINALS or _SLOW_PHASES.get(record) != "captured" or any(actual is owner for _name, actual in record.owners):
        raise TypeError("Basic slow first-write cannot skip an earlier original/fast owner")
    for scope in _slow_suffix(record):
        for source in scope.sources:
            if require_basic_brain_growth_source_custody(source, scope) is owner: return owner
    raise TypeError("Basic slow first-write has no genuine decoder-growth suffix birth")


def _require_growth_previous_retirement(scope, actor, previous):
    if previous in (None, actor): return
    # A failed local reject may retain a real owner/control close ACK. Only
    # its SAME enclosing Root OLD can take over that exact private suffix;
    # an unrelated actor/source is never stolen or converted into Root OLD.
    from .basic_slow_subphase import require_basic_slow_subphase
    require_basic_slow_subphase(previous, step=scope.step, snapshot=scope.snapshot)
    record = _slow_growth(previous)
    current = _SLOW_RETIRING.get(record)
    if (_SLOW_PHASES.get(record) != "rejecting" or current is None or current() is not scope
            or scope not in _slow_suffix(record) or record.snapshot is not actor.source):
        raise TypeError("Basic Root OLD cannot steal another slow/foreign growth retirement")


def require_basic_brain_growth_retirement(scope, actor, source=None):
    """Closed union: original Root OLD, or this actual rejected slow suffix."""
    from .basic_batch_snapshot import _RESTORES
    require_basic_brain_growth(scope)
    if scope.connected_target is not None:
        from .basic_connected_growth import require_basic_connected_growth_retirement
        return require_basic_connected_growth_retirement(scope,actor,source)
    if source is not None: require_basic_brain_growth_source_custody(source, scope)
    if actor in _RESTORES and scope.snapshot is actor.source and actor.source._restoration is actor:
        _require_growth_previous_retirement(scope, actor, scope.retirement_actor)
        if source is not None: _require_growth_previous_retirement(scope, actor, source.retirement_actor)
        return scope
    from .basic_slow_subphase import require_basic_slow_restore
    require_basic_slow_restore(actor, scope.snapshot)
    record = _slow_growth(actor)
    current = _SLOW_RETIRING.get(record)
    if (_SLOW_PHASES.get(record) != "rejecting" or current is None or current() is not scope
            or scope not in _slow_suffix(record) or scope.snapshot is not record.snapshot or scope.batch is not record.batch
            or scope.retirement_actor not in (None, actor) or source is not None and source.retirement_actor not in (None, actor)):
        raise TypeError("Basic growth removal has no exact rejected slow-suffix receipt")
    _require_slow_scope(record, scope)
    return scope


def _finish_slow_growth(record, actor, outcome):
    # All actual suffix owner/control/storage ACKs (or acceptance with no
    # retirement) have completed before releasing only this capture metadata.
    _SLOW_TERMINALS[record] = record.actor, outcome
    record.batch = record.domain = record.snapshot = record.step = record.last = None
    record.events = record.scopes = record.owners = record.containers = ()
    record.suffix = None
    _SLOW_ORIGINS.pop(record, None); _SLOW_SUFFIXES.pop(record, None); _SLOW_RETIRING.pop(record, None)
    _SLOW_PHASES.pop(record, None); _SLOW_CURSORS.pop(record, None); _CUSTODY.discard(record)


def reject_basic_brain_growth_slow(actor):
    from .basic_connected_growth import basic_connected_growth_domain,reject_basic_connected_growth_slow
    if basic_connected_growth_domain(actor.domain):return reject_basic_connected_growth_slow(actor)
    from .basic_slow_subphase import require_basic_slow_restore
    require_basic_slow_restore(actor, actor.snapshot)
    if actor.domain not in _FORESTS: return
    record = _slow_growth(actor)
    terminal = _SLOW_TERMINALS.get(record)
    if terminal is not None:
        if terminal[1] != "rejected": raise RuntimeError("Basic accepted growth cannot become a rejected suffix")
        _finish_slow_growth(record, actor, "rejected"); return
    if _SLOW_PHASES.get(record) == "captured":
        record.suffix = _slow_suffix(record)
        _SLOW_SUFFIXES[record] = tuple(weakref.ref(scope) for scope in record.suffix)
        _SLOW_PHASES[record] = "rejecting"
    if _SLOW_PHASES.get(record) != "rejecting": raise RuntimeError("Basic slow growth has another unresolved fate")
    suffix, forest, batch = _slow_suffix(record), _forest(record.domain), record.batch
    while _SLOW_CURSORS[record] < len(suffix):
        scope = suffix[-1 - _SLOW_CURSORS[record]]
        _SLOW_RETIRING[record] = weakref.ref(scope)
        if scope not in _CLOSED_SCOPES:
            if batch.pending not in (None, scope) or forest["pending"] not in (None, scope):
                raise RuntimeError("Basic slow cleanup refuses a foreign unfinished growth scope")
            batch.pending = forest["pending"] = scope
            if scope.phase != "retired": scope.detach(actor)
        # Actual owner/node detach has ACKed. Keep the scope in this private
        # suffix custody, not as a pending live learned owner, while its
        # derived metadata/storage lease finishes (possibly on a later retry).
        if batch.pending is scope: batch.pending = None
        if forest["pending"] is scope: forest["pending"] = None
        scope.close()  # Lost terminal ACK retries only private mirror cleanup.
        if batch.appended and batch.appended[-1] is scope: batch.appended.pop()
        elif scope in batch.appended: raise BasicSourceIntegrityError("Basic slow suffix was reordered during retirement")
        _SLOW_CURSORS[record] += 1
    if (tuple(batch.appended) != record.scopes or forest["events"] != record.events
            or actor.brain.config.n_layers != record.layers
            or any(tuple(mapping.items()) != items for _name, _container, mapping, items in record.containers)):
        raise BasicSourceIntegrityError("Basic rejected slow growth did not restore its exact entry topology")
    forest["events"] = batch.expected = record.events
    batch.last = record.last
    batch.current_owners = tuple(record.domain._owners.items())
    _finish_slow_growth(record, actor, "rejected")


def accept_basic_brain_growth_slow(actor):
    from .basic_connected_growth import basic_connected_growth_domain,accept_basic_connected_growth_slow
    if basic_connected_growth_domain(actor.domain):return accept_basic_connected_growth_slow(actor)
    from .basic_slow_subphase import require_basic_slow_accept
    require_basic_slow_accept(actor, actor.snapshot)
    if actor.domain not in _FORESTS: return
    record = _slow_growth(actor)
    terminal = _SLOW_TERMINALS.get(record)
    if terminal is not None:
        if terminal[1] != "accepted": raise RuntimeError("Basic rejected growth cannot become accepted")
        _finish_slow_growth(record, actor, "accepted"); return
    if _SLOW_PHASES.get(record) != "captured": raise RuntimeError("Basic slow growth is still retiring a rejected suffix")
    record.batch.require()
    if record.batch.pending is not None or _forest(record.domain)["pending"] is not None:
        raise RuntimeError("Basic slow acceptance retains an unfinished growth constructor")
    _slow_suffix(record)
    _finish_slow_growth(record, actor, "accepted")


def close_basic_brain_growth_slow(actor):
    from .basic_connected_growth import basic_connected_growth_slow_capture,close_basic_connected_growth_slow
    if basic_connected_growth_slow_capture(actor):return close_basic_connected_growth_slow(actor)
    from .basic_slow_subphase import require_basic_slow_close
    require_basic_slow_close(actor)
    if getattr(actor, "growth", None) is None: return
    record, terminal, _origin = _slow_growth_identity(actor)
    if actor.fate == "root-aborted":
        # The actual Native receiver issues this disposition only AFTER the
        # original S0 Root restoration ACK. No topology/learned writes occur
        # here: release the now-obsolete local capture metadata only.
        if terminal is not None and terminal[0]() is not actor:
            raise BasicSourceIntegrityError("Basic Root OLD growth capture has another original actor")
        _finish_slow_growth(record, actor, "root-aborted")
    elif terminal is None or terminal[0]() is not actor or terminal[1] != actor.fate:
        raise RuntimeError("Basic slow growth still lacks its actual local cleanup/acceptance ACK")
    else: _finish_slow_growth(record, actor, actor.fate)


def prepare_basic_brain_growth_batch(snapshot):
    from .basic_connected_growth import basic_connected_growth_domain,prepare_basic_connected_growth_batch
    if basic_connected_growth_domain(snapshot.domain):return prepare_basic_connected_growth_batch(snapshot)
    if snapshot.domain not in _FORESTS: return None
    return BasicBrainGrowthBatch(_KEY, snapshot)


def current_basic_brain_growth_batch(step=None):
    scope = _CURRENT.get()
    if scope is None or scope.batch is None: return None
    require_basic_brain_growth(scope)
    if step is not None and scope.step is not step: raise RuntimeError("Basic growth has another actual active Step")
    return scope.batch


def _target(decoder):
    from .basic_native_factory import basic_domain_for_module, basic_brain_binding
    from . import model
    if type(decoder) is not model.OmniDecoder: raise TypeError("Basic growth needs its actual original decoder")
    domain = basic_domain_for_module(decoder)
    if domain is None: raise TypeError("Basic growth cannot replace a legacy/native16 model")
    from .basic_connected_growth import basic_connected_growth_domain,require_basic_connected_growth_target
    if basic_connected_growth_domain(domain):
        current,binding,_forest_value=require_basic_connected_growth_target(decoder,domain)
        current.require_brain_coverage();return binding.brain,current
    brain, plan = basic_brain_binding(domain)
    if brain.decoder is not decoder or _forest(domain)["plan"]() is not plan:
        raise TypeError("Basic growth borrowed another original Root/decoder")
    domain.require_brain_coverage()
    return brain, domain


def _idle_operations(decoder):
    # Reuse the existing real retained-operation registry checks, not a
    # portable setting/caller's claimed quiescent flag. This constructs no
    # Ultra owner/backend and changes no cursor/statistics state.
    from .ultra_native_growth import _operation_arms
    _operation_arms(decoder)


def _append(decoder, kind, count, prototype):
    from .basic_native_factory import basic_domain_for_module
    from .basic_connected_growth import basic_connected_growth_domain,append_basic_connected_growth
    if basic_connected_growth_domain(basic_domain_for_module(decoder)):
        return append_basic_connected_growth(decoder,kind,count,prototype)
    brain, domain = _target(decoder)
    if type(count) is not int or count < 1: raise ValueError("Basic depth additions must be a positive integer")
    _idle_operations(decoder)
    from .basic_learning import basic_operation_scope, _current_brain_operation
    with basic_operation_scope(brain) as step:
        operation = _current_brain_operation(brain, domain)
        from .basic_slow_subphase import basic_slow_subphase_mutation_entry
        basic_slow_subphase_mutation_entry(step)
        operation.prefix()  # SAME Step/journal; retire earlier causal derivatives before construction.
        batch = step.snapshot._growth
        if type(batch) is not BasicBrainGrowthBatch or batch not in _BATCHES or batch.pending is not None:
            raise RuntimeError("Basic decoder growth has no exact idle original Root participant")
        first = len(decoder.experts) if kind == "expert" else len(decoder.blocks)
        if len(decoder.experts) != len(decoder.expert_prototypes): raise BasicSourceIntegrityError("Basic experts/routes diverged")
        entry = BasicBrainGrowthEntry(kind, first, count, int(brain.config.max_seq_len))
        scope = BasicBrainGrowthScope(_KEY, domain, entry, batch=batch, prototype=prototype)
        batch.pending = scope; batch.appended.append(scope)
        forest = _forest(domain)
        if forest["pending"] is not None: raise RuntimeError("Basic decoder retains another actual growth actor")
        forest["pending"] = scope  # Strong batch custody precedes its first real admission.
        token = _CURRENT.set(scope)
        try:
            scope.build(); scope.publish()
            batch.pending = None; forest["pending"] = None
            scope.prototype = scope.prototype_input = scope.prototype_origin = None
            _PROTOTYPES.pop(scope, None)
            return first if kind == "expert" else list(range(first, first + count))
        except BaseException as error:
            step.mark_failed(); error.retirement_owner = scope
            raise
        finally: _CURRENT.reset(token)


def grow_basic_expert(decoder, prototype=None):
    return _append(decoder, "expert", 1, prototype)


def grow_basic_depth(decoder, add_layers):
    return _append(decoder, "depth", add_layers, None)


def grow_basic_nap_expert(decoder, feed_forward, level, *, interval, rank):
    """Append native plain A/B contacts in the SAME original Basic Root fate."""
    from .basic_native_factory import basic_domain_for_module
    from .basic_connected_growth import basic_connected_growth_domain, append_basic_connected_nap_growth
    if basic_connected_growth_domain(basic_domain_for_module(decoder)):
        return append_basic_connected_nap_growth(decoder, feed_forward, level, interval=interval, rank=rank)
    brain, domain = _target(decoder)
    if domain._namespace is not None:
        raise RuntimeError("Basic Nap named-child growth requires its isolated actual candidate, not a borrowed COW module tree")
    _idle_operations(decoder)
    from .basic_learning import basic_operation_scope, _current_brain_operation
    with basic_operation_scope(brain) as step:
        if step._slow_subphase is not None:
            raise RuntimeError("Nap receiving-memory growth needs its isolated candidate operation boundary")
        operation = _current_brain_operation(brain, domain)
        operation.prefix()
        batch, forest = step.snapshot._growth, _forest(domain)
        if type(batch) is not BasicBrainGrowthBatch or batch not in _BATCHES or batch.pending is not None or forest["pending"] is not None:
            raise RuntimeError("Basic Nap growth has no idle original Root growth participant")
        if (type(feed_forward) is not int or not 0 <= feed_forward < len(decoder.blocks)
                or type(level) is not int or level < 0):
            raise ValueError("Basic Nap growth needs an exact existing FFN and receiving level")
        live = _nap_layout(decoder)
        if basic_nap_growth_layout(tuple(_require_event(event).entry for event in forest["events"])) != live:
            raise BasicSourceIntegrityError("Basic Nap live contacts differ from their original growth receipt")
        existing = live.get(feed_forward, ())
        first = 0 if level >= len(existing) else existing[level][2]
        entry = BasicBrainGrowthEntry("nap-expert", first, 1, int(brain.config.max_seq_len),
            (feed_forward, level, interval, rank))
        basic_growth_entry_recipe(forest["plan"](), entry)
        scope = BasicBrainGrowthScope(_KEY, domain, entry, batch=batch)
        batch.pending = scope; batch.appended.append(scope); forest["pending"] = scope
        token = _CURRENT.set(scope)
        try:
            scope.build(); scope.publish()
            batch.pending = forest["pending"] = None
            decoder.__dict__["_nap_memory_present"] = True
            expert = decoder.blocks[feed_forward].feed_forward.nap_levels[level].experts[first]
            return {"feedForward": feed_forward, "level": level, "expert": first, "rank": rank,
                "updateInterval": interval, "nativeFormat": "basic-ternary", "a": expert.a, "b": expert.b, "record": entry}
        except BaseException as error:
            step.mark_failed(); error.retirement_owner = scope
            raise
        finally: _CURRENT.reset(token)


def restore_basic_brain_growth(domain, source):
    from .basic_native_factory import basic_brain_binding
    from .basic_brain_restore import require_basic_brain_restore_guard
    require_basic_brain_restore_guard(source, domain)
    brain, plan = basic_brain_binding(domain)
    entries = parse_basic_growth_entries(source.record.get("growth"), plan)
    expected_layers = dict(plan.shape)["layers"] + sum(entry.count for entry in entries if entry.kind == "depth")
    expected_experts = sum(entry.count for entry in entries if entry.kind == "expert")
    if brain.config.n_layers != expected_layers or source.metadata.get("expert_count", 0) != expected_experts:
        raise ValueError("Basic restored current topology differs from its exact selected append DATA")
    forest = _forest(domain)
    if forest["events"] or forest["pending"] is not None:
        raise RuntimeError("Basic saved growth can only extend its actual fresh deferred born forest")
    for entry in entries:
        scope = BasicBrainGrowthScope(_KEY, domain, entry, restore_source=source)
        forest["pending"] = scope
        token = _CURRENT.set(scope)
        try:
            scope.build(); scope.publish()
            forest["pending"] = None
            scope.close()
        except BaseException as error:
            error.retirement_owner = domain
            raise
        finally: _CURRENT.reset(token)


def maybe_grow_basic(brain, novelty, prototype):
    """Same organic trigger/overlapping policy, actual plain-owner RCC cost."""
    from .basic_native_factory import basic_domain_for_module
    from .basic_connected_growth import basic_connected_growth_domain,maybe_grow_basic_connected
    if basic_connected_growth_domain(basic_domain_for_module(brain.decoder)):
        return maybe_grow_basic_connected(brain,novelty,prototype)
    if novelty >= brain.config.growth_novelty_threshold: brain.novelty_streak += 1
    else: brain.novelty_streak = max(0, brain.novelty_streak - 1)
    if brain.novelty_streak < brain.config.growth_patience: return False
    from .basic_native_factory import basic_brain_binding
    domain = _target(brain.decoder)[1]; plan = basic_brain_binding(domain)[1]
    entry = BasicBrainGrowthEntry("expert", len(brain.decoder.experts), 1, int(brain.config.max_seq_len))
    _requests, recipes, _buffers = basic_growth_entry_recipe(plan, entry)
    estimate = _safe_bytes(sum(recipe.declaration.layout.payload_bytes + 131072 for recipe in recipes)
        + 65536 + 4096 * len(recipes) + 32 * dict(plan.shape)["dModel"])
    if not brain._allow_substrate_growth(estimate): return False
    grow_basic_expert(brain.decoder, prototype.detach().reshape(-1))
    # The existing SAME Step/controller now owns the new leaves; no legacy
    # strength/stability allocation or second floating optimizer is created.
    brain.novelty_streak = 0; brain.growth_pause = None
    return True


def retire_basic_brain_growth(domain):
    from .basic_connected_growth import basic_connected_growth_domain,retire_basic_connected_growth
    if basic_connected_growth_domain(domain):return retire_basic_connected_growth(domain)
    value = _FORESTS.get(domain)
    if value is None: return
    if domain._phase != "closing" or any(not owner._closed for owner in domain._children):
        raise RuntimeError("Basic growth metadata retires after actual canonical close ACKs only")
    for event in reversed(value["events"]):
        _drop_event_buffers(event); _retire_event_metadata(event)
    pending = value["pending"]
    if pending is not None:
        pending.prototype = pending.prototype_input = pending.prototype_origin = None
        _PROTOTYPES.pop(pending, None)
        if pending.admission is not None:
            if pending.event is not None:
                _drop_event_buffers(pending.event); _retire_event_metadata(pending.event)
            else:
                if pending.prototype_storage is not None:
                    if not torch.UntypedStorage._expired(pending.prototype_storage):
                        raise BasicOwnerCleanupPending(pending, RuntimeError("Basic failed growth activity still has actual aliases"))
                    torch.UntypedStorage._free_weak_ref(pending.prototype_storage); pending.prototype_storage = None
                pending.admission.close()
            pending.admission = None
        for source in pending.sources: source.close()
        pending.sources.clear(); pending.prototype = pending.prototype_input = None
        _CUSTODY.discard(pending); _SCOPE_ORIGINS.pop(pending, None); _CURSORS.pop(pending, None); _FAMILIES.pop(pending, None); _HEADERS.pop(pending, None); _PROTOTYPES.pop(pending, None)
    _FORESTS.pop(domain, None)


def basic_brain_growth_namespace_originals(namespace):
    from .basic_connected_growth import basic_connected_growth_domain,basic_connected_growth_namespace_originals
    if basic_connected_growth_domain(namespace.original):return basic_connected_growth_namespace_originals(namespace)
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    if namespace in _NAMESPACES: return ()
    forest = _forest(namespace.original)
    if forest["pending"] is not None: raise RuntimeError("Basic namespace cannot borrow unresolved decoder growth")
    maps = tuple((name, reference(), reference()._modules, tuple(reference()._modules.items()))
        for name, reference, _identity in forest["containers"])
    _NAMESPACES[namespace] = {"source": weakref.ref(namespace.original), "forest": forest,
        "maps": maps, "copies": None, "private": None, "restored": False,
        "config": namespace.brain.config, "layers": namespace.brain.config.n_layers}
    return ()  # Structural metadata only, never a cloned model/Tensor master.


def require_basic_brain_growth_namespace(namespace):
    from .basic_connected_growth import basic_connected_growth_domain,require_basic_connected_growth_namespace
    if basic_connected_growth_domain(namespace.original):return require_basic_connected_growth_namespace(namespace)
    value = _NAMESPACES.get(namespace)
    if value is None: return
    if value["source"]() is not namespace.original or namespace.brain.config is not value["config"]:
        raise BasicSourceIntegrityError("Basic growth namespace changed its original domain/config")
    for _name, _container, mapping, items in value["maps"]:
        if tuple(mapping.items()) != items:
            raise BasicSourceIntegrityError("Basic private growth changed its original retained module-list beforeimage")


def prepare_basic_brain_growth_namespace(namespace, private):
    from .basic_connected_growth import basic_connected_growth_domain,prepare_basic_connected_growth_namespace
    if basic_connected_growth_domain(namespace.original):return prepare_basic_connected_growth_namespace(namespace,private)
    from .basic_training_namespace import require_basic_namespace_preparation, require_basic_namespace_tree
    require_basic_namespace_preparation(namespace); require_basic_namespace_tree(namespace, private)
    value = _NAMESPACES.get(namespace)
    if value is None: raise TypeError("Basic private growth lacks original metadata custody before its first quota")
    require_basic_brain_growth_namespace(namespace)
    if value["private"] not in (None, private): raise RuntimeError("Basic growth namespace has another actual private domain")
    if value["copies"] is None: value["copies"] = tuple(dict(items) for _name, _container, _mapping, items in value["maps"])
    value["private"] = private
    for (_name, container, before, _items), after in zip(value["maps"], value["copies"]):
        if container._modules is not before and container._modules is not after:
            raise RuntimeError("Basic growth namespace refuses a foreign module-list dictionary")
        container._modules = after
    source = value["forest"]
    if private not in _FORESTS:
        _FORESTS[private] = {"domain": weakref.ref(private), "decoder": source["decoder"], "plan": source["plan"],
            "events": source["events"], "pending": None,
            "containers": tuple((name, weakref.ref(container), id(after))
                for (name, container, _before, _items), after in zip(value["maps"], value["copies"])),
            "borrowed": source["events"]}


def retire_basic_brain_growth_namespace(namespace):
    from .basic_connected_growth import basic_connected_growth_domain,retire_basic_connected_growth_namespace
    if basic_connected_growth_domain(namespace.original):return retire_basic_connected_growth_namespace(namespace)
    value = _NAMESPACES.get(namespace)
    if value is None: return
    from .basic_training_namespace import BasicTrainingNamespace, _ISSUED
    private = value["private"]
    if (type(namespace) is not BasicTrainingNamespace or namespace not in _ISSUED
            or namespace.phase not in ("active", "failed", "closing") or private is not namespace.private_domain
            or private is not None and (private._learning_step is not None or private._batch_snapshot is not None)):
        raise TypeError("Basic private decoder topology retirement lacks its actual quiescent namespace")
    require_basic_brain_growth_namespace(namespace)
    if private is not None:
        forest = _FORESTS[private]
        if forest["pending"] is not None: raise RuntimeError("Basic private growth still retains actual construction custody")
        added = tuple(event for event in forest["events"] if event not in value["forest"]["events"])
        value["added"] = added
        from .basic_brain_controls import retire_basic_brain_growth_namespace_controls
        retire_basic_brain_growth_namespace_controls(namespace)
        for event in added:
            _drop_event_buffers(event)
        expected = basic_growth_record(forest["plan"](), tuple(event.entry for event in forest["events"]))["layers"]
        if value["config"].n_layers not in (value["layers"], expected):
            raise RuntimeError("Basic growth namespace refuses a foreign current layer count")
        value["config"].n_layers = value["layers"]
    for (_name, container, before, _items), after in zip(value["maps"], value["copies"] or ()):
        if container._modules is not before and container._modules is not after:
            raise RuntimeError("Basic private topology retirement refuses another dictionary")
        container._modules = before
    value["restored"] = True


def basic_brain_growth_namespace_added(namespace):
    from .basic_connected_growth import basic_connected_growth_domain,basic_connected_growth_namespace_added
    if basic_connected_growth_domain(namespace.original):return basic_connected_growth_namespace_added(namespace)
    from .basic_training_namespace import BasicTrainingNamespace, _ISSUED
    value = _NAMESPACES.get(namespace)
    if (type(namespace) is not BasicTrainingNamespace or namespace not in _ISSUED or value is None
            or value["private"] is not namespace.private_domain or not namespace._busy
            or namespace.phase not in ("active", "failed", "closing")):
        raise TypeError("Basic private grown controls have no actual namespace retirement issuer")
    added = value.get("added")
    if type(added) is not tuple or any(_require_event(event) is not event for event in added):
        raise RuntimeError("Basic namespace has no actual issued new-child event closure")
    return added


def finish_basic_brain_growth_namespace(namespace):
    from .basic_connected_growth import basic_connected_growth_domain,finish_basic_connected_growth_namespace
    if basic_connected_growth_domain(namespace.original):return finish_basic_connected_growth_namespace(namespace)
    value = _NAMESPACES.get(namespace)
    if value is None: return
    from .basic_training_namespace import BasicTrainingNamespace, _ISSUED
    if type(namespace) is not BasicTrainingNamespace or namespace not in _ISSUED or namespace.phase != "closed" or not value["restored"]:
        raise TypeError("Basic growth namespace metadata retires only after actual final close ACK")
    require_basic_brain_growth_namespace(namespace)
    for event in value.get("added", ()):
        for _path, reference in event.roots:
            module = reference()
            if module is not None:
                from .basic_packed_owner import BasicPackedOwner
                if any(not owner._closed for owner in module.modules() if type(owner) is BasicPackedOwner):
                    raise RuntimeError("Basic private appended owner still lacks actual close ACK")
        _retire_event_metadata(event)
    private = value["private"]
    if private is not None: _FORESTS.pop(private, None)
    _NAMESPACES.pop(namespace, None)


__all__ = ["register_basic_brain_growth", "basic_brain_growth_record", "basic_brain_growth_buffers",
    "require_basic_brain_growth_forest", "basic_brain_growth_born_tree", "basic_brain_growth_pending_owners", "basic_brain_growth_projection_entry",
    "require_basic_brain_growth", "require_basic_brain_growth_request", "BasicBrainGrowthBirth",
    "require_basic_brain_growth_birth", "require_basic_brain_growth_deferred", "require_basic_brain_growth_source_custody",
    "require_basic_brain_growth_retirement", "capture_basic_brain_growth_slow", "require_basic_brain_growth_slow_owner",
    "reject_basic_brain_growth_slow", "accept_basic_brain_growth_slow", "close_basic_brain_growth_slow",
    "prepare_basic_brain_growth_batch",
    "BasicBrainGrowthBatch", "BasicBrainGrowthScope", "BasicBrainGrowthReceipt", "require_basic_brain_growth_receipt",
    "current_basic_brain_growth_batch", "grow_basic_expert", "grow_basic_depth", "grow_basic_nap_expert", "maybe_grow_basic",
    "restore_basic_brain_growth", "retire_basic_brain_growth", "basic_brain_growth_namespace_originals",
    "require_basic_brain_growth_namespace", "prepare_basic_brain_growth_namespace",
    "retire_basic_brain_growth_namespace", "finish_basic_brain_growth_namespace", "basic_brain_growth_namespace_added"]
