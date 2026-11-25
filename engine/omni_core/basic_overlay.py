"""Same-origin sparse overlay using the actual Basic memory/Root journal.

Only new memory identities/replay are adopted. Existing cortical owners and
conflicts are not averaged/replaced. Packed tile scale bytes enter ONLY at a
genuine new zero-trit tile birth; subsequent publications are trits-only CAS.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import threading
import weakref

import torch

from .basic_packed_owner import BasicSourceIntegrityError, BasicOwnerCleanupPending
from .basic_substrate import (_Admission, BasicMemoryReadSource, BasicSynapseRecord, _KEY as _MEMORY_KEY,
    _state_digest, require_basic_substrate, VECTOR_TILE_ROWS, EDGE_TILE_TRITS)
from .basic_ternary_codec import group_bit_span, _group_rank, validate_plain_streams

_KEY = object()
_ACTIVE = ContextVar("basic_actual_overlay", default=None)
_READING = ContextVar("basic_overlay_original_read", default=None)
_SCOPES, _COPIES, _PROPOSALS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_DOCUMENTS = weakref.WeakKeyDictionary()
_TILE_OWNERS = weakref.WeakKeyDictionary()
_TILE_READS = weakref.WeakKeyDictionary()
_FAMILIES = weakref.WeakKeyDictionary()
_CALLBACK_FENCES = weakref.WeakKeyDictionary()
_CLOSED_TILES, _CLOSED_SCOPES, _CLOSING = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()
_FAILED_SCOPES, _RETIRING_SCOPES = weakref.WeakSet(), weakref.WeakSet()
_CUSTODY = set()


def _json(value): return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
def _sha(value): return hashlib.sha256(value).digest()


def _retire_callback_fences(scope):
    """Retry only actual retained modes; never pop a foreign child mode."""
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    pending = _CALLBACK_FENCES.get(scope, [])
    while pending:
        fence = pending[-1]; stack = _get_current_dispatch_mode_stack()
        if fence.mode in stack:
            if not stack or stack[-1] is not fence.mode:
                raise BasicOwnerCleanupPending(scope, RuntimeError("Basic overlay callback fence retains an actual younger Source mode"))
            fence.active = True  # Actual stack witness reconciles an enter/exit RETURN fault.
            fence.close()
        else:
            fence.active = False  # Actual stack proves this original mode already retired.
        pending.pop()
    _CALLBACK_FENCES.pop(scope, None)


def _domains(target, source):
    from .basic_learning import basic_domain_for_brain
    from .basic_native_factory import basic_brain_cleanup_domain
    a, b = basic_domain_for_brain(target), basic_domain_for_brain(source)
    if a is None and b is None:
        if basic_brain_cleanup_domain(target) is not None or basic_brain_cleanup_domain(source) is not None:
            raise RuntimeError("Basic overlay cannot fall back from an unready original native domain")
        return None
    if a is None or b is None or a is b or target is source or target.brain_id == source.brain_id:
        raise ValueError("Basic sparse overlay requires two distinct actual Basic domains")
    from .basic_origin import basic_birth_metadata
    if basic_birth_metadata(target)["basicBirth"] != basic_birth_metadata(source)["basicBirth"]:
        raise ValueError("Basic sparse overlay requires its actual SAME immutable birth; use preserved-parent full merge otherwise")
    if target.config.vsa_dim != source.config.vsa_dim:
        raise ValueError("Basic overlay cannot change the original plain-vector geometry")
    return a, b


def basic_overlay_projection_entry(owner, step=None):
    scope = _ACTIVE.get()
    if scope is None: return
    original = _SCOPES.get(scope)
    if original is None: raise BasicSourceIntegrityError("Basic overlay lost its actual lexical scope")
    from .basic_native_factory import _OWNER_DOMAINS
    if _OWNER_DOMAINS.get(owner) in (scope.target_domain, scope.source_domain) and _READING.get() != (scope, owner):
        raise RuntimeError("Basic overlay cannot borrow another compute/read from its actual callback")


def basic_overlay_domain_cleanup_entry(domain):
    for scope in tuple(_CUSTODY):
        if type(scope) is _Overlay and scope in _SCOPES and domain in _SCOPES[scope][2:4] and (_ACTIVE.get() is scope or scope in _CLOSING):
            raise RuntimeError("Basic overlay close cannot reenter original capture/admission/publication")


@contextmanager
def basic_overlay_callback(batch):
    scope = _ACTIVE.get()
    if scope is None or scope.batch is not batch:
        yield; return
    with scope.callback(): yield


class _Tile:
    def __init__(self, key, scope, memory, owner):
        if key is not _KEY: raise TypeError("Basic tile copy has no caller/serialized issuer")
        self.scope, self.memory, self.owner, self.read = scope, memory, owner, None
        self.codes = self.scales = None
        self.admission = _Admission(scope.target_domain.policy)
        _TILE_OWNERS[self] = (scope,memory,owner,self.admission)
        scope.tiles.append(self)  # Original cleanup custody BEFORE quota.
        with scope.callback(): self.admission.reserve(4 * owner.layout.payload_bytes + 65536, "Basic exact packed overlay tile source")
        token = _READING.set((scope, owner))
        try:
            try:
                self.read = BasicMemoryReadSource(_MEMORY_KEY, memory, owner, 0, owner.layout.weights.count)
                values = {}
                for name, value in owner._canonical():
                    values[name] = b"".join(owner._read_bytes(value, start, min(65536, value.numel() - start))
                        for start in range(0, value.numel(), 65536))
                self.codes, self.scales = values["_basic_codes"], values["_basic_scales_le"]
                validate_plain_streams(owner.layout.weights, self.codes, self.scales)
                if tuple((name, _sha(values[name])) for name, _value in owner._canonical()) != owner._canonical_digest:
                    raise BasicSourceIntegrityError("Basic overlay capture changed its exact original code/scale pair")
            finally:
                candidate = self.read if self.read is not None else owner._active_source
                if type(candidate) is BasicMemoryReadSource and candidate.memory is memory and candidate._owner is owner:
                    self.read = candidate; _TILE_READS[self] = candidate
                    # The child owns the current top mode. Check the family
                    # and both RNGs, but enter NO outer mode across its close.
                    with scope.callback(guard_fence=False): candidate.close()
                    self.read = None; _TILE_READS.pop(self,None)
        finally: _READING.reset(token)
        _COPIES[self] = (scope, memory, owner, self.codes, self.scales, owner.layout)
        scope.require()
    def require(self):
        original = _COPIES.get(self)
        if (original is None or self.scope is not original[0] or self.memory is not original[1] or self.owner is not original[2]
                or self.codes is not original[3] or self.scales is not original[4] or self.owner.layout is not original[5]):
            raise BasicSourceIntegrityError("Basic overlay changed its pre-quota immutable packed source")
        self.scope.require(); return self
    def row_hash(self, start, count):
        self.require(); result = hashlib.sha256(); spec = self.owner.layout.weights
        for group in range(start // 128, (start + count + 127) // 128):
            span = group_bit_span(spec, group); rank = _group_rank(self.codes[span.byte_start:span.byte_start + span.byte_count], span)
            lo, hi = max(start, span.logical_start), min(start + count, span.logical_start + span.trits)
            rank //= 3 ** (lo - span.logical_start)
            scale = self.scales[group * 2:group * 2 + 2]
            for _index in range(lo, hi): rank, trit = divmod(rank, 3); result.update(bytes((trit,)) + scale)
        return result.hexdigest()
    def close(self):
        if self in _CLOSED_TILES: return
        if (self.scope,self.memory,self.owner,self.admission) != _TILE_OWNERS.get(self):
            raise BasicSourceIntegrityError("Basic overlay cleanup refuses a foreign source/admission")
        if self.read is not _TILE_READS.get(self):
            raise BasicSourceIntegrityError("Basic overlay cleanup refuses a foreign retained read Source")
        cleanup = self.scope in _FAILED_SCOPES or self.scope in _RETIRING_SCOPES
        if self.read is not None:
            with self.scope.callback(cleanup=cleanup,guard_fence=False): self.read.close()
            self.read = None; _TILE_READS.pop(self,None)
        with self.scope.callback(cleanup=cleanup):
            self.codes = self.scales = None; _COPIES.pop(self, None)
            self.admission.close()
        _CLOSED_TILES.add(self)
        _TILE_OWNERS.pop(self,None)


class _Overlay:
    def __init__(self, key, target, source, domains, batch=None):
        if key is not _KEY: raise TypeError("Basic overlay scope is actual-caller private")
        self.target, self.source = target, source
        self.target_domain, self.source_domain = domains
        self.target_memory, self.source_memory = require_basic_substrate(target.memory, domains[0]), require_basic_substrate(source.memory, domains[1])
        self.batch, self.step = batch, domains[0]._learning_step if batch is None else batch.step
        self.thread, self.busy, self.closed, self.tiles = threading.get_ident(), True, False, []
        self.owners = tuple(owner for domain in domains for _name, owner in domain._inventory())
        source_owners = self.source_memory._ordered_owners()
        self.source_memory._require_sealed_metadata(); self.target_memory._require_sealed_metadata()
        before = (_state_digest(self.source_memory._metadata_data()), tuple((owner, owner._canonical_state, owner._canonical_digest) for owner in source_owners),
            _sha(self.source_domain._rng_state().numpy().tobytes()), _sha(_json(source.config.to_dict())), _sha(_json(source.replay.checkpoint())))
        self.admission = _Admission(domains[0].policy)
        _FAMILIES[self] = tuple((owner,owner._metadata()[:-2],owner._canonical_state,owner._canonical_state[1]) for owner in self.owners)
        _SCOPES[self] = (target, source, domains[0], domains[1], batch, self.thread, before,
            self.target_memory, self.source_memory, self.admission, self.step)
        _CUSTODY.add(self)
        sizes = sum(0 if memory._metadata_tensor is None else memory._metadata_tensor.numel() for memory in (self.source_memory, self.target_memory))
        token = _ACTIVE.set(self)
        try:
            with self.callback(): self.admission.reserve(12 * sizes + 256 * (len(source.replay) + len(target.replay)) + 65536, "Basic sparse overlay actual metadata and row-digest activity")
            self.source_data = json.loads(_json(self.source_memory._metadata_data()))
            self.target_data = json.loads(_json(self.target_memory._metadata_data()))
            _DOCUMENTS[self] = (self.source_data, _state_digest(self.source_data), self.target_data, _state_digest(self.target_data))
            self.require(verify_bytes=True)
        except BaseException as error:
            self.busy = False; _FAILED_SCOPES.add(self); error.retirement_owner = self
            try: self.close()
            except BaseException as cleanup: error.basic_overlay_cleanup_error = cleanup
            raise
        finally: _ACTIVE.reset(token)
    def require(self, *, verify_bytes=False, cleanup=False):
        original = _SCOPES.get(self)
        if (original is None or self in _CLOSED_SCOPES or self.thread != threading.get_ident()
                or (self.target, self.source, self.target_domain, self.source_domain, self.batch, self.thread) != original[:6]
                or (self.target_memory,self.source_memory,self.admission,self.step) != original[7:]):
            raise BasicSourceIntegrityError("Basic overlay lost its actual original host/domain/batch scope")
        before = original[6]
        docs = _DOCUMENTS.get(self)
        if not cleanup and docs is not None and (self.source_data is not docs[0] or self.target_data is not docs[2]
                or verify_bytes and (_state_digest(self.source_data) != docs[1] or _state_digest(self.target_data) != docs[3])):
            raise BasicSourceIntegrityError("Basic overlay changed its privately captured immutable metadata proposals")
        if verify_bytes and (_state_digest(self.source_memory._metadata_data()) != before[0]
                or tuple((owner, owner._canonical_state, owner._digests()) for owner in self.source_memory._ordered_owners()) != before[1]
                or _sha(self.source_domain._rng_state().numpy().tobytes()) != before[2] or _sha(_json(self.source.config.to_dict())) != before[3]
                or _sha(_json(self.source.replay.checkpoint())) != before[4]):
            raise BasicSourceIntegrityError("Basic overlay callback changed its actual original source metadata, trits/scales or private RNG")
        if verify_bytes:
            for owner,metadata,state,raw in _FAMILIES[self]:
                if (owner._metadata()[:-2]!=metadata or owner._canonical_state is not state
                        or owner._canonical_digest!=raw or owner._digests()!=raw):
                    raise BasicSourceIntegrityError("Basic overlay changed an ORIGINAL target/source cortical or memory canonical family")
        if self.batch is not None and not cleanup: self.batch.require()
        return self
    @contextmanager
    def callback(self, *, cleanup=False, guard_fence=True):
        self.require(verify_bytes=not cleanup,cleanup=cleanup)
        previous = None if self.step is None else self.step._admitting
        if self.step is not None: self.step._admitting = True
        fence=None;rngs=None;trial=None;bindings=None
        try:
            if not cleanup:
                from .basic_packed_owner import _Fence,_tensor_binding
                bindings=tuple((owner,{name:_tensor_binding(value)for name,value in owner._canonical()})for owner,_metadata,_state,_raw in _FAMILIES[self])
                rngs=tuple((domain,domain._generator,domain._rng_state())for domain in(self.target_domain,self.source_domain))
                if self.step is not None:
                    generator=self.step.require_trial_generator();trial=(generator,generator.get_state())
                if guard_fence:
                    fence=_Fence(tuple(value for owner,_metadata,_state,_raw in _FAMILIES[self] for _name,value in owner._canonical()))
                    _CALLBACK_FENCES.setdefault(self,[]).append(fence) # BEFORE mode-entry RETURN can be lost.
                    fence.enter() # Callback-only. Never spans the real child Source/close lifetime.
            yield
        finally:
            try:
                self.require(verify_bytes=not cleanup,cleanup=cleanup)
                if rngs is not None and any(domain._generator is not generator or not torch.equal(domain._rng_state(),state) for domain,generator,state in rngs):
                    raise BasicSourceIntegrityError("Basic overlay callback changed an original source/target private RNG")
                if trial is not None and (self.step.require_trial_generator()is not trial[0]or not torch.equal(trial[0].get_state(),trial[1])):
                    raise BasicSourceIntegrityError("Basic overlay callback changed its actual same-Step trial RNG")
                if bindings is not None:
                    for owner,original in bindings:
                        for name,value in owner._canonical():
                            actual=_tensor_binding(value);before=original.get(name)
                            if before is None or actual[0]==before[0]and actual!=before:
                                raise BasicSourceIntegrityError("Basic overlay callback changed an original canonical geometry/version binding")
            finally:
                try:
                    if fence is not None:_retire_callback_fences(self)
                finally:
                    if self.step is not None: self.step._admitting = previous
    def capture(self, memory, owner): return _Tile(_KEY, self, memory, owner)
    def row_hashes(self, memory, data):
        result = {}
        for tile, owner in enumerate(memory.neuron_vectors._tiles):
            captured = self.capture(memory, owner)
            try:
                for key, actual, row, _updates in data["vectorLocations"]:
                    if actual == tile: result[key] = captured.row_hash(row * memory.space.dimensions, memory.space.dimensions)
            finally: captured.close()
        return result
    def contact_hashes(self, memory, data):
        result = {}
        for tile, owner in enumerate(memory.synapses._tiles):
            captured = self.capture(memory, owner)
            try:
                for key, lane, _record in data["synapses"]:
                    if lane // EDGE_TILE_TRITS == tile: result[key] = captured.row_hash(lane % EDGE_TILE_TRITS, 1)
            finally: captured.close()
        return result
    def close(self):
        if self in _CLOSED_SCOPES: return
        if self.thread != threading.get_ident(): raise RuntimeError("Basic overlay cleanup requires its original thread")
        if self in _CLOSING: raise RuntimeError("Basic overlay cleanup cannot reenter its actual resource callbacks")
        if self.step is not None and any(not tx._closed for tx, _token in self.step._proposals):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic overlay retains its actual pending group publication"))
        if any(original[0] is self and original[1]._active_update is not None for original in tuple(_PROPOSALS.values())):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic overlay retains its original unacknowledged group owner"))
        _CLOSING.add(self); previous_busy=self.busy; self.busy=True; token=_ACTIVE.set(self)
        try:
            _retire_callback_fences(self)
            for value in reversed(self.tiles): value.close()
            self.tiles.clear(); self.source_data = self.target_data = None; _DOCUMENTS.pop(self,None)
            cleanup=self in _FAILED_SCOPES or self in _RETIRING_SCOPES
            with self.callback(cleanup=cleanup): self.admission.close()
            if not cleanup:self.require(verify_bytes=True)
            self.closed, self.busy = True, False; _CLOSED_SCOPES.add(self); _SCOPES.pop(self, None); _FAMILIES.pop(self,None); _CUSTODY.discard(self)
            _FAILED_SCOPES.discard(self);_RETIRING_SCOPES.discard(self)
        except BaseException:
            _FAILED_SCOPES.add(self)
            raise
        finally:
            _ACTIVE.reset(token); _CLOSING.discard(self)
            if self not in _CLOSED_SCOPES:self.busy=previous_busy


def retire_basic_overlay_sources(domain):
    for scope in tuple(_CUSTODY):
        if type(scope) is _Overlay and scope in _SCOPES and domain in _SCOPES[scope][2:4]:
            if domain._phase!="closing"or not domain._busy:raise RuntimeError("Basic overlay post-fate cleanup needs its actual closing domain")
            _RETIRING_SCOPES.add(scope);scope.close()


def require_basic_overlay_scale_birth(receipt, birth):
    from .basic_substrate import BasicSubstrateBirth, _BIRTHS, _CURRENT
    original = _COPIES.get(receipt) if type(receipt) is _Tile else None
    if original is None: raise TypeError("Basic copied scales have no actual sealed tile source")
    scope = original[0]; receipt.require()
    if (type(birth) is not BasicSubstrateBirth or birth not in _BIRTHS or scope.batch is not birth.batch or _CURRENT.get() is not scope.batch
            or _ACTIVE.get() is not scope or birth.owner is not None or birth.complete or birth.registered
            or birth.declaration.layout != original[5] or birth.role not in ("vector", "edge")
            or birth.index != str(len(scope.target_memory.neuron_vectors._tiles) if birth.role == "vector" else len(scope.target_memory.synapses._tiles))):
        raise TypeError("Basic source scales enter ONLY this actual new zero-trit tile birth")
    return original[4]


class BasicOverlayProposalSource:
    def __init__(self, key, scope, owner, tile):
        if key is not _KEY: raise TypeError("Basic overlay proposal has no public issuer")
        self.scope, self.batch, self.step, self.owner, self.tile = scope, scope.batch, scope.step, owner, tile
        from .basic_router_batch import _MEMORY_RETURNS
        from .basic_substrate import _BIRTH_ORIGINS
        birth = next((source for source in self.batch.appended if _MEMORY_RETURNS.get(source) is owner
            and source in _BIRTH_ORIGINS and _BIRTH_ORIGINS[source][4] is tile.scales), None)
        if (birth is None or owner in dict(self.batch.original_owners).values() or birth.owner is not owner
                or owner._canonical_digest != (("_basic_codes", birth._source_sha[0]), ("_basic_scales_le", birth._source_sha[1]))):
            raise TypeError("Basic overlay trit copy requires its genuine NEW zero-trit/source-scale initializer RETURN")
        self.group_count, self.before = owner.layout.weights.groups, owner._canonical_state
        _PROPOSALS[self] = (scope, owner, tile, self.before,self.batch,self.step,self.group_count,birth)
    def descriptors(self):
        from .basic_group_update import BasicGroupReplacement
        require_basic_overlay_proposal(self, self.owner)
        for group in range(self.group_count): yield BasicGroupReplacement("weights", group, None)  # Existing scales NEVER updated.
    def replacement(self, stream, group, spec, span, covering):
        require_basic_overlay_proposal(self, self.owner)
        if stream != "weights" or spec is not self.owner.layout.weights or self.owner._canonical_state is not self.before:
            raise ValueError("Basic overlay has another actual original group geometry")
        rank = _group_rank(self.tile.codes[span.byte_start:span.byte_start + span.byte_count], span)
        values = []
        for _index in range(span.trits): rank, value = divmod(rank, 3); values.append(value - 1)
        return tuple(values)


def require_basic_overlay_proposal(value, owner):
    from .basic_substrate import _CURRENT
    original = _PROPOSALS.get(value) if type(value) is BasicOverlayProposalSource else None
    if (original is None or value.scope is not original[0] or value.owner is not original[1] or owner is not original[1]
            or value.tile is not original[2] or value.before is not original[3]
            or (value.batch,value.step,value.group_count) != original[4:7]
            or _ACTIVE.get() is not value.scope or _CURRENT.get() is not value.batch or value.step is not value.batch.step
            or value.batch.phase not in ("planning", "applying")):
        raise TypeError("Basic overlay proposal lost its genuine same-Root memory source")
    value.tile.require(); value.batch.require_owner(owner); return value


def _identity(brain, domain, memory, data, rows):
    from .basic_native_state import basic_domain_state_record
    record = basic_domain_state_record(domain)
    replay = [brain._overlay_tensor_sha256(value) for value in brain.replay]
    parameter = brain.parameter_checksum()
    config = hashlib.sha256(_json(brain.config.to_dict())).hexdigest()
    return {"stateSha256": hashlib.sha256(_json({"domain": record, "memory": data, "rows": rows, "replay": replay, "parameters": parameter, "config": config})).hexdigest(),
        "parameterSha256": parameter, "configSha256": config,
        "counts": {"neurons": len(data["neurons"]), "assemblies": len(data["assemblies"]), "synapses": len(data["synapses"]), "replayExamples": len(replay)}, "replaySha256": replay}


def _preview(scope):
    source, target = scope.source_data, scope.target_data
    source_rows = scope.row_hashes(scope.source_memory, source); target_rows = scope.row_hashes(scope.target_memory, target)
    source_contacts = scope.contact_hashes(scope.source_memory, source); target_contacts = scope.contact_hashes(scope.target_memory, target)
    a = _identity(scope.source, scope.source_domain, scope.source_memory, source, source_rows)
    b = _identity(scope.target, scope.target_domain, scope.target_memory, target, target_rows)
    ids = {item["id"] for item in target["assemblies"]}; fingerprints = {item["fingerprint"] for item in target["assemblies"]}
    rows = [key for key in source["neurons"] if key not in target["neurons"]]
    assemblies = [item for item in source["assemblies"] if item["id"] not in ids and item["fingerprint"] not in fingerprints
        and (item["id"] in rows or source_rows[item["id"]] == target_rows.get(item["id"]))]
    contacts = [item for item in source["synapses"] if item[0] not in scope.target_memory.synapses]
    additions = {"neurons": len(rows), "assemblies": len(assemblies), "synapses": len(contacts), "replayExamples": sum(value not in set(b["replaySha256"]) for value in a["replaySha256"])}
    duplicates = {key: a["counts"][key] - additions[key] for key in additions}
    old_contacts = {item[0]: item for item in target["synapses"]}
    descriptor = {"schemaVersion": 1, "sourceBrainId": scope.source.brain_id, "targetBrainId": scope.target.brain_id,
        "sourceStateSha256": a["stateSha256"], "targetStateSha256": b["stateSha256"], "sourceParameterSha256": a["parameterSha256"], "targetParameterSha256": b["parameterSha256"],
        "sourceConfigSha256": a["configSha256"], "targetConfigSha256": b["configSha256"], "engineSchemaVersion": 1,
        "sourceCounts": a["counts"], "targetCounts": b["counts"], "additions": additions, "duplicates": duplicates,
        "divergent": {"neurons": sum(key in target["neurons"] and (value != target["neurons"][key] or source_rows[key] != target_rows[key]) for key, value in source["neurons"].items()),
            "assemblies": sum(item["id"] in ids and item not in target["assemblies"] for item in source["assemblies"]),
            "synapses": sum(item[0] in old_contacts and (item[2] != old_contacts[item[0]][2] or source_contacts[item[0]] != target_contacts[item[0]]) for item in source["synapses"])}, "weightsAveraged": False}
    return {**descriptor, "digest": hashlib.sha256(_json(descriptor)).hexdigest()}, (set(rows), assemblies, contacts, set(b["replaySha256"]))


def preview_basic_overlay(target, source):
    domains = _domains(target, source)
    if domains is None: return NotImplemented
    scope = _Overlay(_KEY, target, source, domains); token = _ACTIVE.set(scope)
    try: return _preview(scope)[0]
    except BaseException:
        _FAILED_SCOPES.add(scope);raise
    finally:
        try: scope.close()
        finally: scope.busy = False; _ACTIVE.reset(token)


def _apply(scope, selected):
    """This frame's metadata/replay proposals die before scratch retirement."""
    new_rows, assemblies, contacts, replay = selected
    batch, memory = scope.batch, scope.target_memory
    with batch.mutation(), torch.no_grad():
        metadata_bytes = sum(len(_json(scope.source_data["neurons"][key])) for key in new_rows)
        metadata_bytes += sum(len(_json(item)) for item in assemblies) + sum(len(_json(item)) for item in contacts)
        if new_rows or assemblies or contacts:
            memory._check_growth(8 * metadata_bytes + 64 * (len(new_rows) + len(contacts)) + 65536)
        for role, locations, actual_owners in (("vector", scope.source_data["vectorLocations"], scope.source_memory.neuron_vectors._tiles),
                ("edge", contacts, scope.source_memory.synapses._tiles)):
            for index, actual in enumerate(actual_owners):
                chosen = [item for item in locations if item[1] == index and item[0] in new_rows] if role == "vector" else [item for item in contacts if item[1] // EDGE_TILE_TRITS == index]
                if not chosen: continue
                tile = scope.capture(scope.source_memory, actual)
                target_map = memory.neuron_vectors if role == "vector" else memory.synapses
                destination = len(target_map._tiles)
                owner = batch.append(role, str(destination), actual.layout, 1., copy_receipt=tile)
                target_map._tiles.append(owner); target_map._sealed_tiles.add(destination)
                if role == "vector":
                    for key, _old_tile, row, updates in chosen:
                        memory.neurons[key] = json.loads(_json(scope.source_data["neurons"][key]))
                        target_map._locations[key], target_map._updates[key] = (destination, row), updates
                    target_map._revision += len(chosen)
                else:
                    for key, lane, metadata in chosen:
                        target_map._records[key] = BasicSynapseRecord(memory, json.loads(_json(metadata)), destination * EDGE_TILE_TRITS + lane % EDGE_TILE_TRITS)
                    target_map.graph_revision += len(chosen)
                memory._mark_state_changed(); batch.note_metadata()
                batch.before_states[owner] = owner._canonical_state
                batch.phase, batch.step.phase = "planning", "planning"
                proposal = BasicOverlayProposalSource(_KEY, scope, owner, tile); batch.proposals.append(proposal)
                batch._publish((proposal,))
                if owner._digests() != (("_basic_codes", _sha(tile.codes)), ("_basic_scales_le", _sha(tile.scales))):
                    raise BasicSourceIntegrityError("Basic overlay did not preserve the exact source packed code/scale bytes")
                _PROPOSALS.pop(proposal, None); tile.close()
        for item in assemblies:
            memory.assemblies.append(json.loads(_json(item)))
            memory.assembly_vectors._members[item["id"]] = None
        if assemblies: memory._mark_state_changed()
        batch.note_metadata()
        from .unlearning_replay import learning_replay
        for value in learning_replay(scope.source):
            checksum = scope.source._overlay_tensor_sha256(value)
            if checksum not in replay: scope.target._append_replay(value, importance=1.); replay.add(checksum)


def merge_basic_overlay(target, source, expected_digest, *, context_overlay=None):
    domains = _domains(target, source)
    if domains is None: return NotImplemented
    from .basic_learning import basic_operation_scope
    with basic_operation_scope(target) as step:
        if (step.phase != "collecting" or step._bindings or step._proposals or step.snapshot._publication is not None
                or step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0]):
            raise RuntimeError("Basic overlay requires its actual completed current prefix, not pending unrelated learning")
        batch = step.snapshot._memory
        scope = _Overlay(_KEY, target, source, domains, batch); token = _ACTIVE.set(scope)
        try:
            preview, selected = _preview(scope)
            if preview["digest"] != expected_digest: raise ValueError("Basic exact packed overlay changed after review")
            try: _apply(scope, selected)
            finally: del selected
            scope.require(verify_bytes=True)
        except BaseException:
            _FAILED_SCOPES.add(scope);raise
        finally:
            try: scope.close()
            finally: scope.busy = False; _ACTIVE.reset(token)
        from .retained_context_merge import publish_context_overlay
        with publish_context_overlay(target, context_overlay):
            target.save()  # ONE actual enclosing Root fate; no independent store/head acceptance.
        result = {"targetBrainId": target.brain_id, "sourceBrainId": source.brain_id, "concepts": preview["additions"]["neurons"],
            "ideas": preview["additions"]["assemblies"], "relations": preview["additions"]["synapses"], "replayExamples": preview["additions"]["replayExamples"],
            "weightsAveraged": False, "reviewedDigest": expected_digest, "metrics": target.metrics()}
        target.events.append("overlay-merged", result)
        return result
