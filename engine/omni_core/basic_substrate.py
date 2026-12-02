"""Plain Basic's learned memory graph in its existing native domain.

The six neural module roots do not own this graph.  Vector tiles and sparse
edge tiles are nevertheless genuine BasicPackedOwner participants on the SAME
policy, pager, private CPU generator and enclosing batch.  Only canonical
radix-3 trits and one F16 scale per128 values are learned.  The named graph
records carry topology/activity, never contact strength, resistance or timing.

No full Brain is constructed here.  Imported records are DATA; the private
native factory/restore and enclosing snapshot issue every live participant.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from itertools import repeat
import json
import math
import re
import struct
import threading
import weakref

import torch
from torch.nn import functional as F

from .basic_packed_owner import (BasicPackedOwner, BasicOwnerCleanupPending,
    BasicSourceIntegrityError, _BasicOutputStorage, _Fence, _safe_bytes, _tensor_binding)
from .basic_ternary_codec import iter_pack_trits, iter_pack_scales, iter_pack_shared_scale, iter_unpack_trits, _group_rank
from .basic_ternary_layout import (BASIC_TERNARY_FORMAT, BasicOwnerLayout,
    MAX_SAFE_INTEGER, BasicTernarySpec, group_bit_span)
from .packed_vsa_vectors import PackedTernaryVectorView
from .vsa import NeuralSubstrate, HypervectorSpace, _RevisionedNodes


FORMAT, VERSION = "omni-basic-substrate", 1
VECTOR_TILE_ROWS, EDGE_TILE_TRITS = 64, 128
_KEY = object()
_SUBSTRATES, _BATCHES, _BIRTHS, _PROPOSALS = (weakref.WeakSet() for _ in range(4))
_RECEIPTS = weakref.WeakSet()
_READS = weakref.WeakSet()
_MEMORY_OUTPUTS = weakref.WeakSet()
_CLOSE_PREPARED = weakref.WeakSet()
_NAMESPACE_VIEWS, _NAMESPACE_FRAMES = weakref.WeakSet(), weakref.WeakKeyDictionary()
_NAMESPACE_ORIGINS, _NAMESPACE_RETURNS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_BY_DOMAIN, _ORIGINS, _BIRTH_ORIGINS, _PROPOSAL_ORIGINS = (weakref.WeakKeyDictionary() for _ in range(4))
_CONNECTED_BINDINGS = weakref.WeakKeyDictionary()
_CURRENT = ContextVar("omni_actual_basic_substrate_batch", default=None)
_CUSTODY = set()
_FORBIDDEN = frozenset(("connection_strength", "connection_state", "resistance", "plasticity",
    "eligibility", "stability", "parallel_count", "parallel_records", "latent_weight"))


def _identifier(value):
    if type(value) is not str or not value or len(value.encode("utf-8")) > 8192:
        raise ValueError("Basic memory needs a bounded exact identifier")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic memory " + label + " must be an exact safe integer")
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")


def _state_digest(value):
    digest = hashlib.sha256()
    for chunk in json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=(",", ":")).iterencode(value):
        digest.update(chunk.encode("utf-8"))
    return digest.digest()


def basic_substrate_for_domain(domain):
    from .basic_native_factory import require_basic_domain
    require_basic_domain(domain)
    value = _BY_DOMAIN.get(domain)
    return None if value is None else require_basic_substrate(value, domain)


def _connected_binding(memory):
    value = _CONNECTED_BINDINGS.get(memory)
    if value is not None:
        from .basic_connected_memory import require_basic_connected_memory_binding
        require_basic_connected_memory_binding(value, memory)
    return value


def _memory_member(memory, domain):
    binding = _connected_binding(memory)
    return (_BY_DOMAIN.get(domain) is memory if binding is None
            else binding.collection.domain is domain and binding.memory is memory)


def _memory_owner_name(memory, role, index):
    binding = _connected_binding(memory)
    return ("memory." + role + ".blocks." + str(index) if binding is None
            else binding.qualified(role, index))


def _memory_raw_name(memory, owner):
    binding = _connected_binding(memory)
    return owner.owner_id if binding is None else binding.raw_name(owner)


def _memory_batch_member(batch):
    if batch.snapshot._memory is batch: return True
    from .basic_connected_memory import basic_connected_memory_batch_member
    return basic_connected_memory_batch_member(batch.snapshot._memory, batch)


def _memory_batch(snapshot, memory):
    value = snapshot._memory
    if type(value) is BasicSubstrateBatch: return value if value.memory is memory else None
    if value is not None:
        from .basic_connected_memory import require_basic_connected_memory_batch
        return require_basic_connected_memory_batch(value).child_for(memory)
    return None


def _namespace_frame_member(frame):
    actual = _NAMESPACE_FRAMES.get(frame.namespace)
    if actual is frame: return True
    from .basic_connected_memory import basic_connected_memory_namespace_member
    return basic_connected_memory_namespace_member(actual, frame)


def _connected_binding_source_root(memory, domain):
    binding = _CONNECTED_BINDINGS.get(memory)
    if binding is None: return domain._root._modules.get("memory")
    from .basic_connected_memory import basic_connected_memory_module_at
    return basic_connected_memory_module_at(domain, binding.path)


def require_basic_substrate(value, domain=None):
    original = _ORIGINS.get(value) if type(value) is BasicNeuralSubstrate else None
    if type(value) is not BasicNeuralSubstrate or value not in _SUBSTRATES or original is None:
        raise TypeError("Basic memory lacks its actual private same-domain constructor")
    actual, dimensions, seed, thread, policy, pager, module_root = original
    from .basic_native_factory import require_basic_domain
    require_basic_domain(actual)._require_origin()
    if (value.domain is not actual or domain is not None and actual is not domain
            or not _memory_member(value, actual) or value.space.dimensions != dimensions
            or value.space.seed != seed or value._thread != thread or threading.get_ident() != thread
            or actual.policy is not policy or actual.pager is not pager or value._module_root is not module_root or value._closed):
        raise BasicSourceIntegrityError("Basic memory changed its original domain/policy/pager/geometry")
    value._require_maps()
    return value


def construct_basic_substrate(domain, dimensions, *, seed, growth_guard=None):
    """Attach fresh, empty plain memory; no legacy weighted initializer runs."""
    from .basic_native_factory import require_basic_domain, _COMPONENT_ORIGINS, basic_brain_binding
    require_basic_domain(domain).require_ready()
    _integer(dimensions, "dimensions", 16); _integer(seed, "seed")
    if seed >= 1 << 63 or domain in _BY_DOMAIN or domain._learning_step is not None:
        raise RuntimeError("Basic memory must attach once at the original fresh domain boundary")
    origin = _COMPONENT_ORIGINS.get(domain)
    if origin is None: raise TypeError("Basic memory has no genuine domain factory")
    if origin[0] == "brain-v1":
        brain, plan = basic_brain_binding(domain)
        if dimensions != plan.config.vsa_dim or seed != plan.config.seed or brain.__dict__.get("memory") is not None:
            raise ValueError("Basic memory differs from its actual original Brain recipe")
    elif origin[0] != "matrix-v1":
        raise TypeError("Basic memory component controls require an actual plain matrix domain")
    # The seed labels deterministic, nonlearned VSA cues only.  Learned random
    # updates use the original domain generator through its actual Step.
    value = BasicNeuralSubstrate(_KEY, domain, dimensions, seed, growth_guard)
    if "memory" in domain._root._modules: raise BasicSourceIntegrityError("Basic domain already contains another memory namespace")
    domain._root.add_module("memory", value._module_root)
    domain._nodes.update({"memory" + ("." + name if name else ""): module
        for name, module in value._module_root.named_modules()})
    value._namespace_attached = True
    basic_substrate_module_root(value)
    return value


def basic_substrate_owners(domain):
    value = basic_substrate_for_domain(domain)
    if value is None: return ()
    if _CONNECTED_BINDINGS.get(value) is not None:
        from .basic_connected_memory import basic_connected_memory_roots
        return tuple((owner.owner_id, owner) for _path, memory in basic_connected_memory_roots(domain)
            for owner in memory._ordered_owners())
    return tuple((owner.owner_id, owner) for owner in value._ordered_owners())


def basic_substrate_module_root(memory):
    value = require_basic_substrate(memory)
    root = value._module_root
    if (type(root) is not torch.nn.Module or tuple(root._modules) != ("vectors", "edges")
            or root._parameters or root._buffers):
        raise BasicSourceIntegrityError("Basic memory changed its privately issued structural module namespace")
    actual = []
    for role in ("vectors", "edges"):
        module = root._modules[role]
        if (type(module) is not torch.nn.Module or tuple(module._modules) != ("blocks",)
                or module._parameters or module._buffers):
            raise BasicSourceIntegrityError("Basic memory role acquired undeclared canonical/control modules")
        blocks = module._modules["blocks"]
        if type(blocks) is not torch.nn.Module or blocks._parameters or blocks._buffers:
            raise BasicSourceIntegrityError("Basic memory tiles replaced their original structural container")
        for index, (key, owner) in enumerate(blocks._modules.items()):
            if (key != str(index) or type(owner) is not BasicPackedOwner
                    or owner.owner_id != _memory_owner_name(value, role, index)):
                raise BasicSourceIntegrityError("Basic memory has aliased/reordered/unowned actual canonical tiles")
            actual.append(owner)
    if len(actual) != len(value._ordered_owners()) or any(a is not b for a, b in zip(actual, value._ordered_owners())):
        raise BasicSourceIntegrityError("Basic memory module namespace differs from its actual privately issued tile inventory")
    return root


def basic_substrate_record(domain):
    value = basic_substrate_for_domain(domain)
    if value is None: return None
    value._require_sealed_metadata()
    return value._record()


def basic_substrate_state_tensors(domain):
    value = basic_substrate_for_domain(domain)
    if value is None: return {}
    value._require_sealed_metadata()
    if _CONNECTED_BINDINGS.get(value) is not None:
        from .basic_connected_memory import basic_connected_memory_tensors
        return basic_connected_memory_tensors(domain)
    return {} if value._metadata_tensor is None else {"basic.memory.structure": value._metadata_tensor}


def require_basic_substrate_batch(value):
    if type(value) is not BasicSubstrateBatch or value not in _BATCHES:
        raise TypeError("Basic memory mutation requires its actual enclosing snapshot participant")
    return value.require()


def current_basic_substrate_batch(step=None):
    value = _CURRENT.get()
    if value is None: return None
    require_basic_substrate_batch(value)
    if step is not None and value.step is not step:
        raise RuntimeError("Basic memory source belongs to another actual learning Step")
    return value


def prepare_basic_substrate_batch(snapshot):
    from .basic_batch_snapshot import require_basic_batch_snapshot
    require_basic_batch_snapshot(snapshot, snapshot.domain)
    value = basic_substrate_for_domain(snapshot.domain)
    if value is None: return None
    if _CONNECTED_BINDINGS.get(value) is not None:
        from .basic_connected_memory import prepare_basic_connected_memory_batch
        return prepare_basic_connected_memory_batch(snapshot)
    return BasicSubstrateBatch(_KEY, snapshot, value)


class _BasicSpace(HypervectorSpace):
    """Deterministic cue arithmetic; never creates a second Torch generator."""
    def symbol(self, name):
        label = (str(self.seed) + ":" + str(name)).encode("utf-8")
        result = torch.empty(self.dimensions, dtype=torch.float32)
        for start in range(0, self.dimensions, 256):
            block = hashlib.sha256(label + b"\0" + str(start // 256).encode("ascii")).digest()
            for index in range(min(256, self.dimensions - start)):
                result[start + index] = 1. if (block[index // 8] >> (index % 8)) & 1 else -1.
        return result


class _MemoryOutput(_BasicOutputStorage):
    def __init__(self, owner):
        super().__init__(owner)
        from .basic_tables import _RAM_OWNERS
        self.policy, self.grant_field = owner._policy, "lease"
        _RAM_OWNERS.add(self)
        _MEMORY_OUTPUTS.add(self)
    def retry_cleanup(self):
        from .basic_tables import _RAM_PENDING
        pending = _RAM_PENDING.get(self)
        if pending is not None:
            source = self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation != "cleanup":
                raise RuntimeError("Basic memory unknown output grant requires actual owner cleanup")
            pending.close()
        return super().retry_cleanup()


def basic_memory_output_pending(value):
    from .basic_tables import _RAM_PENDING
    return type(value) is _MemoryOutput and value in _MEMORY_OUTPUTS and value in _RAM_PENDING


def require_basic_substrate_read(source, owner=None):
    if (type(source) is not BasicMemoryReadSource or source not in _READS or source._closed
            or owner is not None and source._owner is not owner):
        raise TypeError("Basic memory activity read has no actual private read issuer")
    return source.require()


class BasicMemoryReadSource:
    """Real pin/fence/output custody, including interrupted close ACKs."""
    def __init__(self, key, memory, owner, start, count):
        if key is not _KEY: raise TypeError("Basic memory reads have no caller/serialized issuer")
        from .basic_host_phase import basic_host_projection_entry
        basic_host_projection_entry(owner)
        from .basic_overlay import basic_overlay_projection_entry
        basic_overlay_projection_entry(owner)
        self.memory, self._owner, self.domain = require_basic_substrate(memory), owner, memory.domain
        self._thread, self._operation, self._closed = threading.get_ident(), "memory-row-activity", False
        self._preparing = self._admitting = self._computing = self._closing_call = False
        self._pin, self._fence, self._promise = None, None, None
        self.start, self.count, self._original = start, count, None
        self._learning_step = owner.__dict__.get("_basic_learning_step")
        with owner._claim_lock:
            if (owner._closed or owner._closing_call or owner._active_source is not None or owner._active_update is not None
                    or owner._phase not in ("idle", "basic-learning") or owner not in memory._ordered_owners()):
                raise RuntimeError("Basic memory activity cannot borrow another live/partial owner operation")
            _READS.add(self); _CUSTODY.add(self); memory._read_scopes.add(self)
            owner._active_source, owner._phase = self, "memory-read-preparation"
        self._preparing = True
        try:
            self._pin = self.domain.pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self.domain.policy)
            self._original = owner._metadata(), owner._canonical_state, owner._digests()
            if self._original[2] != owner._canonical_digest:
                raise BasicSourceIntegrityError("Basic memory read rejected unsealed actual learned bytes")
            self._fence = _Fence(tuple(value for _name, value in owner._canonical())); self._fence.enter()
            owner._phase = "memory-read"
        except BaseException as error:
            error.retirement_owner = self
            raise
        finally: self._preparing = False
    def require(self):
        owner = self._owner
        if (self not in _READS or self._closed or threading.get_ident() != self._thread
                or owner._active_source is not self or owner._phase not in ("memory-read-preparation", "memory-read", "memory-read-closing")
                or owner._policy is not self.domain.policy or owner._pager is not self.domain.pager
                or self not in self.memory._read_scopes):
            raise BasicSourceIntegrityError("Basic memory read lost its actual owner/thread/policy closure")
        if self._original is not None and (owner._metadata(), owner._canonical_state, owner._digests()) != self._original:
            raise BasicSourceIntegrityError("Basic memory read callback changed its exact original canonical source")
        return self
    def read(self):
        from .basic_tables import _reserve
        self.require()
        if self._computing or self._promise is not None: raise RuntimeError("Basic memory read cannot reenter or produce twice")
        self._computing = True
        try:
            self._promise = _MemoryOutput(self._owner)
            self._admitting = True
            try:
                _reserve(self._promise, _safe_bytes(4 * self.count + 4096), "Basic memory transient row activity")
            finally: self._admitting = False
            self.require()
            result = torch.empty(self.count, dtype=torch.float32); self._promise.bind(result)
            end, cursor, owner = self.start + self.count, 0, self._owner
            for group in range(self.start // 128, (end + 127) // 128):
                span = group_bit_span(owner.layout.weights, group)
                raw = owner._read_bytes(owner._basic_codes, span.byte_start, span.byte_count)
                rank = _group_rank(raw, span)
                lo, hi = max(self.start, span.logical_start), min(end, span.logical_start + span.trits)
                rank //= 3 ** (lo - span.logical_start)
                for _index in range(lo, hi):
                    rank, trit = divmod(rank, 3); result[cursor] = trit - 1; cursor += 1
            self.require()
            if cursor != self.count: raise BasicSourceIntegrityError("Basic memory read lost its exact group extent")
            return result
        finally:
            self._computing = False
            if self._promise is not None: self._promise.close()
    def close(self):
        if self._closed: return
        if threading.get_ident() != self._thread or self._preparing or self._admitting or self._computing or self._closing_call:
            raise RuntimeError("Basic memory close cannot reenter its actual admission/read callback")
        self._closing_call = True
        try:
            owner = self._owner
            if owner._active_source is not self: raise BasicSourceIntegrityError("Basic memory close lost original actual custody")
            owner._phase = "memory-read-closing"
            if self._fence is not None: self._fence.close(); self._fence = None
            if self._pin is not None: self._pin.close(); self._pin = None
            with owner._claim_lock:
                if self._learning_step is not None:
                    from .basic_learning import require_basic_learning_step
                    require_basic_learning_step(self._learning_step, owner)
                    if owner.__dict__.get("_basic_learning_step") is not self._learning_step:
                        raise RuntimeError("Basic memory close refuses another actual learning owner")
                    owner._phase = "basic-learning"
                else: owner._phase = "idle"
                owner._active_source = None
            self._closed = True; self.memory._read_scopes.discard(self); _CUSTODY.discard(self)
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._closing_call = False
    def retry_cleanup(self): self.close()


def _levels(owner, start, count, *, memory=None):
    """Decode only actual requested scalar activity, never a learned master."""
    _integer(start, "read start"); _integer(count, "read count")
    if start + count > owner.layout.weights.count:
        raise ValueError("Basic memory activity read exceeds its real canonical owner")
    from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
    domain = require_basic_domain(_OWNER_DOMAINS.get(owner))
    domain._require_origin()
    registered = domain.pager._owners.get(owner)
    if (domain._owners.get(owner.owner_id) is not owner or registered is None or registered.name != owner.owner_id
            or owner._policy is not domain.policy or owner._pager is not domain.pager):
        raise BasicSourceIntegrityError("Basic memory read lost its exact actual domain/pager owner registration")
    step = owner.__dict__.get("_basic_learning_step")
    if step is None: owner.retry_cleanup()
    else: owner._cleanup_learning_outputs(step)
    memory = basic_substrate_for_domain(domain) if memory is None else require_basic_substrate(memory, domain)
    if memory is None: raise TypeError("Basic memory activity owner has no actual substrate binding")
    source = BasicMemoryReadSource(_KEY, memory, owner, start, count)
    try: return source.read()
    finally: source.close()


class BasicVectorMap(MutableMapping):
    """Named row views over actual same-domain, zero-born 64-row tiles."""
    packed_authoritative = True
    def __init__(self, memory):
        self.memory, self.dimensions, self.seed = memory, memory.space.dimensions, memory.space.seed
        self._locations, self._tiles, self._updates, self._revision = {}, [], {}, 0
        self._sealed_tiles = set()  # Imported group scales cannot host unrelated future rows.
    @property
    def revision(self): return self._revision
    @property
    def storage_bytes(self): return sum(owner.layout.payload_bytes for owner in self._tiles)
    def parameter_accounting(self):
        allocated = sum(owner.layout.logical_parameters for owner in self._tiles)
        return {"rows": len(self), "baseContacts": len(self) * self.dimensions,
            "repeatedContacts": 0, "logicalParameters": allocated, "learnedBytes": self.storage_bytes,
            "structuralBytes": len(self._locations) * 24, "connectionStateBytes": 0,
            "rowEnvelopeBytes": 0, "allocatedStateBytes": self.storage_bytes}
    def current_snapshot(self): return "basic-memory:%x:%d" % (id(self), self._revision)
    def __len__(self): return len(self._locations)
    def __iter__(self): return iter(self._locations)
    def __contains__(self, key): return key in self._locations
    def _address(self, key):
        tile, row = self._locations[key]
        return self._tiles[tile], row * self.dimensions
    def levels(self, key):
        owner, start = self._address(key)
        return _levels(owner, start, self.dimensions, memory=self.memory)
    weighted_levels = levels
    def __getitem__(self, key):
        activity = self.levels(key)
        # In-place normalization retains the already admitted output storage.
        activity.div_(max(float(activity.norm().item()), 1e-8))
        return activity
    def packed_row(self, key):
        owner, start = self._address(key)
        return {"owner": owner.owner_id, "start": start, "count": self.dimensions}
    def update_count(self, key): return self._updates[key]
    def __setitem__(self, key, value):
        key = _identifier(key); batch = self.memory._batch()
        levels = self.memory._quantize(value)
        if key not in self._locations:
            used = set(self._locations.values())
            available = next(((tile, row) for tile in range(len(self._tiles)) if tile not in self._sealed_tiles
                for row in range(VECTOR_TILE_ROWS) if (tile, row) not in used), None)
            if available is None:
                tile, row = len(self._tiles), 0
                owner = batch.append("vector", str(tile), BasicOwnerLayout(VECTOR_TILE_ROWS, self.dimensions), 1.)
                self._tiles.append(owner)
            else: tile, row = available
            self._locations[key], self._updates[key] = (tile, row), 0
        owner, start = self._address(key)
        batch.replace(owner, start, levels)
        self._updates[key] += 1; self._revision += 1
        self.memory._mark_state_changed()
    def adapt(self, key, target, rate):
        batch = self.memory._batch()
        wanted = self.plan_adaptation(key, target, rate)
        owner, start = self._address(key)
        batch.replace(owner, start, wanted)
        self._updates[key] += 1; self._revision += 1
        self.memory._mark_state_changed()
        return self[key]
    def plan_adaptation(self, key, target, rate):
        """One bounded row proposal; canonical rows stay unchanged in planning."""
        batch = self.memory._batch()
        rate = float(rate)
        if not math.isfinite(rate) or not 0 <= rate <= 1: raise ValueError("Basic memory adaptation rate is invalid")
        target = self.memory._quantize(target)
        owner, start = self._address(key)
        old = self.levels(key)
        from .training_randomness import learning_rand
        batch.note_metadata()
        selected = learning_rand((self.dimensions,), dtype=torch.float32, device="cpu") < rate
        return tuple(int(target[i]) if bool(selected[i]) else int(old[i]) for i in range(self.dimensions))
    def __delitem__(self, key):
        self.memory._batch()
        raise RuntimeError("Basic memory row retirement requires a typed topology mutation, not mapping deletion")
    def decode_rows(self, keys):
        if len(keys) > 64: raise ValueError("Basic memory row decode is bounded to64 transient rows")
        return torch.stack([self[key] for key in keys])


class BasicSynapseRecord(MutableMapping):
    """Topology/activity plus a read-through plain trit; no contact metadata."""
    def __init__(self, memory, metadata, lane):
        self.memory, self.metadata, self.lane = memory, metadata, lane
    def __iter__(self): return iter((*self.metadata, "effective_weight"))
    def __len__(self): return len(self.metadata) + 1
    def __getitem__(self, key):
        if key == "effective_weight":
            owner, offset = self.memory.synapses._address(self.lane)
            return int(_levels(owner, offset, 1, memory=self.memory)[0])
        return self.metadata[key]
    def __setitem__(self, key, value):
        self.memory._batch()
        if key in _FORBIDDEN: raise ValueError("plain Basic does not own per-contact " + key)
        if key == "effective_weight":
            value = NeuralSubstrate.exact_effective_weight(value)
            owner, offset = self.memory.synapses._address(self.lane)
            self.memory._batch().replace(owner, offset, (value,))
        elif key in self.metadata:
            self.metadata[key] = value
        else: raise KeyError("plain Basic synapse has no field " + str(key))
        self.memory.synapses.graph_revision += 1
        self.memory._mark_state_changed()
    def __delitem__(self, key): raise RuntimeError("Basic synapse fields have a closed schema")


class BasicSynapseMap(MutableMapping):
    def __init__(self, memory):
        self.memory, self._records, self._tiles, self.graph_revision = memory, {}, [], 0
        self._sealed_tiles = set()
    def __len__(self): return len(self._records)
    def __iter__(self): return iter(self._records)
    def __getitem__(self, key): return self._records[key]
    def _address(self, lane): return self._tiles[lane // EDGE_TILE_TRITS], lane % EDGE_TILE_TRITS
    def __setitem__(self, key, record):
        key = _identifier(key); batch = self.memory._batch()
        if key in self._records: raise ValueError("Basic sparse topology cannot replace an existing contact identity")
        if type(record) is not dict or set(record).intersection(_FORBIDDEN):
            raise ValueError("Basic sparse birth cannot adopt strengthened/eligibility state")
        required = {"id", "source_id", "target_id", "kind", "uses", "last_updated_at", "effective_weight"}
        if set(record) != required or record["id"] != key:
            raise ValueError("Basic sparse contact differs from its exact closed topology schema")
        used = {value.lane for value in self._records.values()}
        lane = next((tile * EDGE_TILE_TRITS + offset for tile in range(len(self._tiles)) if tile not in self._sealed_tiles
            for offset in range(EDGE_TILE_TRITS) if tile * EDGE_TILE_TRITS + offset not in used), None)
        if lane is None:
            tile = len(self._tiles); lane = tile * EDGE_TILE_TRITS
            self._tiles.append(batch.append("edge", str(tile), BasicOwnerLayout(1, EDGE_TILE_TRITS), 1.))
        value = NeuralSubstrate.exact_effective_weight(record["effective_weight"])
        metadata = {field: item for field, item in record.items() if field != "effective_weight"}
        result = BasicSynapseRecord(self.memory, metadata, lane)
        self._records[key] = result
        owner, offset = self._address(lane); batch.replace(owner, offset, (value,))
        self.graph_revision += 1; self.memory._mark_state_changed()
    def __delitem__(self, key): raise RuntimeError("Basic graph retirement requires its enclosing typed topology actor")
    def resident_items(self): return self._records.items()
    def connected_records(self, identifiers):
        identifiers = set(identifiers)
        return (record for record in self._records.values()
            if record["source_id"] in identifiers or record["target_id"] in identifiers)
    def iter_weighted_edges(self):
        for record in self._records.values():
            yield record["source_id"], record["target_id"], record["effective_weight"]
    iter_effective_edges = iter_weighted_edges
    def synaptic_use_count(self): return sum(record["uses"] for record in self._records.values())
    @property
    def storage_bytes(self): return sum(owner.layout.payload_bytes for owner in self._tiles)


class _Admission:
    """Same-policy real grant with retained unknown-return cleanup custody."""
    def __init__(self, policy):
        from .basic_tables import _RAM_OWNERS
        self.policy, self.lease, self.grant_field, self.value = policy, None, "lease", None
        _RAM_OWNERS.add(self); _CUSTODY.add(self)
    def reserve(self, amount, purpose):
        from .basic_tables import _reserve
        _reserve(self, _safe_bytes(amount), purpose)
        return self
    def close(self):
        from .basic_tables import _retire
        _retire(self)
        self.value = None; _CUSTODY.discard(self)


def _mutating(method):
    def invoke(self, *args, **kwargs):
        batch = self._batch()
        with batch.mutation(): return method(self, *args, **kwargs)
    invoke.__name__, invoke.__doc__ = method.__name__, method.__doc__
    return invoke


class BasicNeuralSubstrate(NeuralSubstrate):
    """Existing VSA assembly/recall behavior with only plain learned owners."""
    SCHEMA = "basic-neural-substrate-1"
    CONNECTION_STRENGTH_LEVELS = 1
    SYNAPSE_CLASS = BasicSynapseMap
    def __init__(self, key, domain, dimensions, seed, growth_guard, *, _connected_binding=None):
        if key is not _KEY: raise TypeError("plain memory constructor has no public/serialized issuer")
        if _connected_binding is not None:
            from .basic_connected_memory import require_basic_connected_memory_binding
            require_basic_connected_memory_binding(_connected_binding, self)
            if _CONNECTED_BINDINGS.get(self) is not _connected_binding or _connected_binding.collection.domain is not domain:
                raise TypeError("Basic connected memory omitted its actual pre-admission original namespace")
        self.domain, self._thread, self._closed = domain, threading.get_ident(), False
        self._module_root, self._namespace_attached = torch.nn.Module(), False
        for role in ("vectors", "edges"):
            container = torch.nn.Module(); container.add_module("blocks", torch.nn.Module())
            self._module_root.add_module(role, container)
        self.space = _BasicSpace(dimensions, seed)
        self._metadata_tensor, self._metadata_admission = None, None
        self._read_scopes = set()
        self._retired_metadata, self._growth_admissions = [], []
        self._initial_admission, self._busy = None, False
        self.neurons, self.assemblies = _RevisionedNodes(), []
        self.neuron_vectors = BasicVectorMap(self)
        self.assembly_vectors = PackedTernaryVectorView(self.neuron_vectors)
        self.synapses = BasicSynapseMap(self)
        self._recall_graph_cache = None
        self._assembly_index_source, self._assembly_indexed_count = None, 0
        self._assembly_by_id, self._assembly_by_fingerprint = {}, {}
        self._statistical_index_source, self._statistical_indexed_count = None, 0
        self._statistical_pair_index, self._statistical_atom_index = defaultdict(set), defaultdict(set)
        self.growth_events = self.growth_pauses = self.state_revision = 0
        self.growth_guard = growth_guard
        self.persistence_manifest, self._persistence_store_root = None, None
        self._weighted_representation_cache = None
        self.attention_epoch, self.attention_legacy_raw_active = 0, False
        self.attention_active_neuron_ids, self.attention_recalled_assembly_ids = set(), set()
        self.attention_eligible_synapse_ids = set()
        self._persistence_record_groups, self._persistence_records_per_shard = {}, 0
        self._last_recall_audit = {"rule": "plain-basic-recurrent-settling", "exactTernaryContribution": True,
            "latentMagnitudeUsed": False, "settledRounds": 0, "inhibitoryEdges": 0,
            "inhibitorySignals": 0, "suppressedAssemblies": 0}
        _SUBSTRATES.add(self)
        if _connected_binding is None or _connected_binding.path == "memory": _BY_DOMAIN[domain] = self
        _ORIGINS[self] = domain, dimensions, seed, self._thread, domain.policy, domain.pager, self._module_root
        self._maps = self.neurons, self.assemblies, self.neuron_vectors, self.assembly_vectors, self.synapses
        self._fresh_digest = _state_digest(self._metadata_data())
        _CUSTODY.add(self)
        try:
            # There is no fake learned anchor owner in fresh empty memory.
            self._initial_admission = _Admission(domain.policy)
            self._initial_admission.reserve(16384, "Basic empty learned memory topology/control")
            require_basic_substrate(self, domain)
        except BaseException as error:
            error.retirement_owner = self
            raise

    def _require_maps(self):
        if (any(actual is not original for actual, original in zip(
                (self.neurons, self.assemblies, self.neuron_vectors, self.assembly_vectors, self.synapses), self._maps))
                or self.assembly_vectors.backing is not self.neuron_vectors or self.neuron_vectors.memory is not self
                or self.synapses.memory is not self):
            raise BasicSourceIntegrityError("Basic memory replaced an original canonical graph/vector mapping")

    def _ordered_owners(self):
        vectors, edges = list(self.neuron_vectors._tiles), list(self.synapses._tiles)
        snapshot = self.domain._batch_snapshot
        batch = None if snapshot is None else _memory_batch(snapshot, self)
        if type(batch) is BasicSubstrateBatch and batch in _BATCHES and batch.memory is self:
            from .basic_router_batch import _MEMORY_RETURNS, _MEMORY_RETIREMENTS
            from .basic_batch_snapshot import _RESTORES
            for source in batch.appended:
                if source.owner is None: continue
                destination = vectors if source.role == "vector" else edges
                actor = _MEMORY_RETIREMENTS.get(source)
                retired = (actor in _RESTORES and actor is snapshot._restoration and source.retirement_actor is actor
                    and source.owner._closed and source.owner._pager_retired and source.owner._buffers_retired)
                registry = self._module_root._modules["vectors" if source.role == "vector" else "edges"]._modules["blocks"]
                if retired and registry._modules.get(source.index) is not source.owner:
                    destination[:] = [owner for owner in destination if owner is not source.owner]
                    continue
                # The initializer RETURN is privately recorded by the common
                # append actor; a mutable complete/registered flag is not it.
                if (_MEMORY_RETURNS.get(source) is source.owner
                        and registry._modules.get(source.index) is source.owner
                        and source.owner not in destination):
                    destination.append(source.owner)
        return tuple(vectors) + tuple(edges)

    def _batch(self):
        require_basic_substrate(self)
        from .basic_learning import require_basic_learning_step
        step = require_basic_learning_step(self.domain._learning_step)
        snapshot = self.domain._batch_snapshot
        if step.snapshot is not snapshot or snapshot._memory is None:
            raise RuntimeError("Basic memory requires the existing same-domain enclosing beforeimage")
        batch = require_basic_substrate_batch(_memory_batch(snapshot, self))
        if batch.memory is not self: raise RuntimeError("Basic memory batch has another actual substrate")
        if _CURRENT.get() is batch and batch._callback_depth:
            raise RuntimeError("Basic memory cannot mutate from its own quota/read/cleanup callback")
        return batch

    def _quantize(self, value):
        batch = self._batch(); dimensions = self.space.dimensions
        batch.admit_scratch(_safe_bytes(64 * dimensions + 4096), "Basic one-row source quantization")
        if (not isinstance(value, torch.Tensor) or value.is_complex() or value.dtype == torch.bool
                or value.numel() != dimensions or not bool(torch.isfinite(value).all())):
            raise ValueError("Basic memory source must be one finite real neural activity row")
        raw = value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        threshold = float(raw.abs().max().item()) * .25
        return tuple(1 if float(x) > threshold else -1 if float(x) < -threshold else 0 for x in raw)

    def _check_growth(self, estimated_bytes):
        batch = self._batch()
        estimated_bytes = max(1, int(estimated_bytes))
        batch.note_metadata()
        allowed = True
        with batch.callback():
            if self.growth_guard is not None: allowed = self.growth_guard(estimated_bytes)
        if not allowed:
            self.growth_pauses += 1
            from .vsa import SubstrateResourcePause
            raise SubstrateResourcePause("plain memory growth reached the actual host reserve")
        admission = _Admission(self.domain.policy)
        self._growth_admissions.append(admission)  # Original custody precedes the real admission.
        with batch.callback(): admission.reserve(estimated_bytes, "Basic sparse memory metadata growth")

    def _mark_state_changed(self):
        self.state_revision += 1
        self._recall_graph_cache = None

    @staticmethod
    def _synapse_strength(record):
        return 1 if record["effective_weight"] else 0

    @staticmethod
    def _synapse_contribution(record): return NeuralSubstrate.exact_effective_weight(record["effective_weight"])

    @staticmethod
    def _parallel_synapse_records(record): return (record,)

    def effective_eligibility(self, synapse):
        # Compatibility readout is current endpoint coactivity, not a stored
        # per-contact eligibility/timing number or a learned forward scale.
        source, target = self.neurons.get(synapse["source_id"], {}), self.neurons.get(synapse["target_id"], {})
        return min(self.effective_activation(source), self.effective_activation(target))

    def _signed_eligibility(self, synapse):
        return self.effective_eligibility(synapse) * self._synapse_contribution(synapse)

    def _strengthen_synapse(self, source, target, timestamp, *, kind, amount):
        if source == target: return
        batch = self._batch(); identifier = "%s>%s:%s" % (source, target, kind)
        existing = self.synapses.get(identifier)
        if existing is None:
            self._check_growth(1024 + 4 * len(identifier))
            self.synapses[identifier] = {"id": identifier, "source_id": source, "target_id": target,
                "kind": kind, "uses": 1, "last_updated_at": timestamp,
                "effective_weight": 1 if amount > 0 else -1 if amount < 0 else 0}
            self.growth_events += 1
        else:
            existing["uses"] += 1
            existing["last_updated_at"] = timestamp
            # A plain contact changes only its trit.  Repetition cannot mint a
            # strength byte, extra contacts, a resistance or an accumulator.
            from .training_randomness import learning_rand
            batch.note_metadata()
            draw = float(learning_rand((1,), dtype=torch.float32, device="cpu")[0])
            if draw < min(1., abs(float(amount))):
                previous = existing["effective_weight"]
                direction = 1 if amount > 0 else -1 if amount < 0 else 0
                existing["effective_weight"] = max(-1, min(1, previous + direction))
        self.mark_attention_synapse(identifier); self._mark_state_changed()

    def reinforce_contacts(self, contacts, reinforcement, salience):
        self._batch()
        for contact in contacts:
            activity = self.effective_eligibility(contact)
            sign = self._synapse_contribution(contact)
            if sign and activity > 0:
                self._strengthen_synapse(contact["source_id"], contact["target_id"], contact["last_updated_at"],
                    kind=contact["kind"], amount=sign * .018 * float(salience) * float(reinforcement) * activity)

    def _adapt_coactive_vectors(self, neuron_ids, importance):
        """Local five-neighbor activity; never a decoded whole-row FP cache.

        All candidates see unchanged actual canonical rows.  Only packed
        candidate trits are staged until that pass ends, then the SAME Root
        publishes the real row updates.  No source-order accidental overwrite
        and no strength/resistance/eligibility side state are introduced.
        """
        if len(neuron_ids) < 2: return
        batch, dimensions = self._batch(), self.space.dimensions
        spec = BasicTernarySpec(dimensions)
        batch.admit_scratch(_safe_bytes(64 * dimensions + len(neuron_ids) * (spec.code_bytes + 512)),
            "Basic local coactivity and packed candidate rows")
        rate_base = .02 + .05 * max(0., min(1., float(importance)))
        planned = []
        for index, identifier in enumerate(neuron_ids):
            context = torch.zeros(dimensions, dtype=torch.float32)
            magnitude = 0.
            for neighbor in range(max(0, index - 2), min(len(neuron_ids), index + 3)):
                if neighbor == index or neuron_ids[neighbor] == identifier: continue
                other = neuron_ids[neighbor]
                kind = "co-activates" if neighbor > index else "associates"
                contact = self.synapses.get("%s>%s:%s" % (identifier, other, kind))
                if contact is None: continue
                effective = self._synapse_contribution(contact) * self.effective_eligibility(contact)
                if effective == 0: continue
                activity = self.space.permute(self.neuron_vectors[other], steps=neighbor - index)
                context.add_(activity, alpha=float(effective)); magnitude += abs(effective)
            if magnitude <= 1e-8: continue
            context.div_(magnitude)
            exposure = max(0, int(self.neurons[identifier].get("exposures", 0)))
            rate = rate_base / (1. + .05 * math.log1p(exposure))
            target = self.neuron_vectors.plan_adaptation(identifier, context, rate)
            planned.append((identifier, b"".join(iter_pack_trits(target, dimensions))))
        for identifier, codes in planned:
            owner, start = self.neuron_vectors._address(identifier)
            batch.replace(owner, start, tuple(iter_unpack_trits(spec, codes)))
            self.neuron_vectors._updates[identifier] += 1
            self.neuron_vectors._revision += 1
        if planned: self._mark_state_changed()

    def _effective_recall_graph(self):
        """Read each actual sparse tile once, without a learned weight cache."""
        adjacency, incoming = defaultdict(list), defaultdict(int)
        records, eligible, inhibitory = tuple(self.synapses._records.values()), 0, 0
        for tile, owner in enumerate(self.synapses._tiles):
            activity = _levels(owner, 0, EDGE_TILE_TRITS, memory=self)
            for lane, record in enumerate(records[tile * EDGE_TILE_TRITS:(tile + 1) * EDGE_TILE_TRITS]):
                effective = int(activity[lane])
                source, target = record["source_id"], record["target_id"]
                if not effective or source not in self.neurons or target not in self.neurons: continue
                adjacency[source].append((target, effective)); incoming[target] += 1
                eligible += 1; inhibitory += int(effective < 0)
        return adjacency, incoming, eligible, inhibitory

    @_mutating
    def learn(self, *args, **kwargs): return super().learn(*args, **kwargs)
    @_mutating
    def learn_statistical(self, *args, **kwargs): return super().learn_statistical(*args, **kwargs)
    @_mutating
    def learn_vector(self, *args, **kwargs): return super().learn_vector(*args, **kwargs)
    @_mutating
    def edit_neuron_by_id(self, *args, **kwargs): return super().edit_neuron_by_id(*args, **kwargs)
    @_mutating
    def record_recall_activity(self, *args, **kwargs): return super().record_recall_activity(*args, **kwargs)
    @_mutating
    def clear_attention_activity(self, *args, **kwargs): return super().clear_attention_activity(*args, **kwargs)

    @_mutating
    def decay(self, amount=.002, *, synapses=None):
        amount = float(amount)
        if not math.isfinite(amount) or not 0 <= amount <= 1: raise ValueError("Basic memory decay is invalid")
        for neuron in self.neurons.values():
            neuron["activation"] *= 1. - amount
            neuron["uncertainty"] = min(1., float(neuron.get("uncertainty", .5))
                + amount / (1. + max(0, int(neuron.get("exposures", 0)))))
        from .training_randomness import learning_rand
        for synapse in self.synapses.values() if synapses is None else synapses:
            current = synapse["effective_weight"]
            self._batch().note_metadata()
            if current and float(learning_rand((1,), dtype=torch.float32, device="cpu")[0]) < amount:
                synapse["effective_weight"] = 0
        self._mark_state_changed()

    def _metadata_data(self):
        for record in self.synapses._records.values():
            if type(record) is not BasicSynapseRecord or record.memory is not self or set(record.metadata).intersection(_FORBIDDEN):
                raise BasicSourceIntegrityError("Basic memory adopted nonplain contact metadata")
        result = {"format": FORMAT, "version": VERSION, "dimensions": self.space.dimensions,
            "seed": self.space.seed, "neurons": dict(self.neurons), "assemblies": list(self.assemblies),
            "vectorLocations": [[key, tile, row, self.neuron_vectors._updates[key]]
                for key, (tile, row) in self.neuron_vectors._locations.items()],
            "assemblyAliases": list(self.assembly_vectors._members),
            "synapses": [[key, record.lane, dict(record.metadata)] for key, record in self.synapses._records.items()],
            "vectorTiles": [_memory_raw_name(self, owner) for owner in self.neuron_vectors._tiles],
            "edgeTiles": [_memory_raw_name(self, owner) for owner in self.synapses._tiles],
            "growthEvents": self.growth_events, "growthPauses": self.growth_pauses,
            "stateRevision": self.state_revision, "vectorRevision": self.neuron_vectors._revision,
            "graphRevision": self.synapses.graph_revision, "neuronGraphRevision": self.neurons.graph_revision,
            "attentionEpoch": self.attention_epoch, "legacyRawActive": self.attention_legacy_raw_active,
            "activeNeuronIds": sorted(self.attention_active_neuron_ids),
            "recalledAssemblyIds": sorted(self.attention_recalled_assembly_ids),
            "eligibleSynapseIds": sorted(self.attention_eligible_synapse_ids)}
        if self.neuron_vectors._sealed_tiles: result["sealedVectorTiles"] = sorted(self.neuron_vectors._sealed_tiles)
        if self.synapses._sealed_tiles: result["sealedEdgeTiles"] = sorted(self.synapses._sealed_tiles)
        return result

    def _require_sealed_metadata(self):
        current = _state_digest(self._metadata_data())
        if self._metadata_tensor is None:
            if current != self._fresh_digest:
                raise BasicSourceIntegrityError("Basic memory has unsealed actual structural/activity state")
            return
        if hashlib.sha256(self._metadata_tensor.numpy().tobytes()).digest() != current:
            raise BasicSourceIntegrityError("Basic memory metadata differs from its actual canonical DATA tensor")

    def _seal_metadata(self, batch):
        require_basic_substrate_batch(batch)
        data = self._metadata_data()
        size = sum(len(part.encode("utf-8")) for part in json.JSONEncoder(ensure_ascii=False, allow_nan=False,
            sort_keys=True, separators=(",", ":")).iterencode(data))
        admission = _Admission(self.domain.policy)
        batch.admissions.append(admission)
        with batch.callback(): admission.reserve(_safe_bytes(3 * size + 4096), "Basic current sparse memory DATA")
        raw = _json(data)
        if len(raw) != size: raise BasicSourceIntegrityError("Basic metadata source changed during its actual admission")
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        admission.value = tensor
        previous = self._metadata_admission
        if previous is not None: self._retired_metadata.append(previous)
        self._metadata_tensor, self._metadata_admission = tensor, admission
        batch.admissions.remove(admission)
        self._require_sealed_metadata()
        # Only the genuine enclosing ORIGINAL beforeimage survives the batch.
        # Intermediate local metadata generations are not independent fates;
        # retaining every such JSON tensor would create quadratic RAM growth.
        if previous is not None and previous is not batch.original_admission:
            with batch.callback(): previous.close()
            self._retired_metadata.remove(previous)

    def _record(self):
        vectors, edges = self.neuron_vectors._tiles, self.synapses._tiles
        logical_vectors = sum(owner.layout.logical_parameters for owner in vectors)
        logical_edges = sum(owner.layout.logical_parameters for owner in edges)
        return {"format": FORMAT, "version": VERSION, "encoding": BASIC_TERNARY_FORMAT,
            "groupTrits": 128, "scaleType": "F16", "dimensions": self.space.dimensions, "seed": self.space.seed,
            "neuronVectorRows": len(self.neuron_vectors), "assemblyAliases": len(self.assembly_vectors),
            "synapseCount": len(self.synapses), "logicalVectorParameters": logical_vectors,
            "logicalSynapseParameters": logical_edges,
            "learnedPayloadBytes": sum(owner.layout.payload_bytes for owner in self._ordered_owners()),
            "topologyBytes": 0 if self._metadata_tensor is None else self._metadata_tensor.numel(),
            "vectorTileRows": VECTOR_TILE_ROWS, "edgeTileTrits": EDGE_TILE_TRITS,
            "owners": [{"name": owner.owner_id, "rows": owner.layout.rows, "columns": owner.layout.columns,
                "bias": False, "role": "vector" if owner in vectors else "edge"}
                for owner in self._ordered_owners()]}

    def metadata(self, include_records=True):
        result = self._record()
        if include_records: result["structure"] = self._metadata_data()
        return result

    def parameter_accounting(self):
        record = self._record()
        return {"logicalParameters": record["logicalVectorParameters"] + record["logicalSynapseParameters"],
            "learnedBytes": record["learnedPayloadBytes"], "structuralBytes": record["topologyBytes"],
            "plainTrits": True, "perContactStateBytes": 0}

    def _weighted_migration_groups(self): return {"vectors": set(), "synapses": set()}
    def native_weighted_migration_required(self): return False
    def enable_paged_vectors(self, *_args, **_kwargs):
        # Every learned tile already uses the actual native pager.  It must
        # never migrate into the old strengthened PackedTernaryVectors format.
        return {"vectorCount": len(self.neuron_vectors), "storageBytes": self.neuron_vectors.storage_bytes,
            "alreadyPaged": True, "encoding": BASIC_TERNARY_FORMAT}
    def tensor_state(self, prefix="substrate."):
        raise RuntimeError("Basic memory tensors are staged by its actual same-domain MSS source")
    def save_sharded(self, *_args, **_kwargs):
        raise RuntimeError("Basic memory cannot publish an independent legacy substrate generation")
    @classmethod
    def from_state(cls, *_args, **_kwargs):
        raise TypeError("Basic memory restore requires its actual same-domain native MSS issuer")


def require_basic_substrate_birth(source, owner):
    original = _BIRTH_ORIGINS.get(source) if type(source) is BasicSubstrateBirth else None
    if type(source) is not BasicSubstrateBirth or source not in _BIRTHS or original is None:
        raise TypeError("Basic memory birth has no actual private enclosing mutation issuer")
    batch, domain, declaration, codes, scales, role, index, thread = original
    from .native_core_paging import current_native_core_pager
    if (source.batch is not batch or source.domain is not domain or source.declaration is not declaration
            or source.codes is not codes or source.scales is not scales or source.role != role or source.index != index
            or source._thread != thread or threading.get_ident() != thread or _CURRENT.get() is not batch
            or source not in batch.appended or not batch.step._admitting
            or current_native_core_pager() is not domain.pager or type(owner) is not BasicPackedOwner
            or owner.layout is not declaration.layout or owner.owner_id != declaration.qualified_name
            or owner._policy is not domain.policy or owner._pager is not domain.pager
            or owner._native_loading_checkpoint):
        raise BasicSourceIntegrityError("Basic memory birth lost its actual original source/owner/admission")
    batch.require()
    if source.owner is None:
        source.owner = owner
        domain._children.append(owner)  # Before its FIRST genuine quota callback.
    elif source.owner is not owner:
        raise RuntimeError("Basic memory birth cannot initialize another actual owner")
    return source


class BasicSubstrateBirth:
    """Canonical zero tiles, strongly retained before any allocation effect."""
    def __init__(self, key, batch, role, index, layout, scale, *, copy_receipt=None):
        if key is not _KEY: raise TypeError("Basic memory birth is actual-batch private")
        require_basic_substrate_batch(batch)
        if role not in ("vector", "edge") or type(layout) is not BasicOwnerLayout or layout.bias:
            raise ValueError("Basic memory birth has another actual plain tile geometry")
        self.batch, self.domain, self.role, self.index = batch, batch.domain, role, _identifier(index)
        from .basic_native_factory import BasicMatrixDeclaration
        name = _memory_owner_name(batch.memory, "vectors" if role == "vector" else "edges", int(index))
        scale_bytes = b"".join(iter_pack_scales((scale,), 1, chunk_bytes=2))
        canonical_scale = struct.unpack("<e", scale_bytes)[0]
        self.declaration = BasicMatrixDeclaration(name, layout, canonical_scale)
        self.owner, self.complete, self.registered, self.retirement_actor = None, False, False, None
        self._thread, self._admission = threading.get_ident(), _Admission(self.domain.policy)
        self.before_rng = self.domain._rng_state()
        self.codes, self.scales = None, None
        _BIRTHS.add(self); batch.appended.append(self); _CUSTODY.add(self)
        copied_scales = None
        if copy_receipt is not None:
            from .basic_overlay import require_basic_overlay_scale_birth
            copied_scales = require_basic_overlay_scale_birth(copy_receipt, self)
        with batch.callback():
            self._admission.reserve(_safe_bytes(2 * layout.payload_bytes + 65536), "Basic actual memory tile birth source")
        spec = layout.weights
        self.codes = b"".join(iter_pack_trits(repeat(0, spec.count), spec.count))
        if copy_receipt is not None:
            if require_basic_overlay_scale_birth(copy_receipt, self) is not copied_scales:
                raise BasicSourceIntegrityError("Basic imported birth lost its exact sealed original scale bytes")
        self.scales = copied_scales if copied_scales is not None else b"".join(iter_pack_shared_scale(canonical_scale, spec.groups))
        self._source_sha = hashlib.sha256(self.codes).digest(), hashlib.sha256(self.scales).digest()
        _BIRTH_ORIGINS[self] = batch, self.domain, self.declaration, self.codes, self.scales, role, index, self._thread
    def bind(self, owner): return require_basic_substrate_birth(self, owner)
    def require(self, owner): return self.bind(owner)
    def fill(self, owner):
        self.require(owner)
        originals = owner._metadata(), owner._inventory()
        result = []
        for name, data, digest in (("_basic_codes", self.codes, self._source_sha[0]),
                ("_basic_scales_le", self.scales, self._source_sha[1])):
            target = owner._buffers[name]
            if target.numel() != len(data): raise BasicSourceIntegrityError("memory birth target changed its original extent")
            for start in range(0, len(data), 65536):
                self.require(owner)
                if (owner._metadata(), owner._inventory()) != originals:
                    raise BasicSourceIntegrityError("memory birth callback changed its exact original target")
                raw = data[start:start + 65536]
                owner._require_window(); owner._window[:len(raw)] = raw
                with torch.no_grad(): target[start:start + len(raw)].copy_(owner._window_tensor[:len(raw)])
            if owner._digest(target) != digest:
                raise BasicSourceIntegrityError("plain memory tile differs from its actual canonical zero source")
            result.append((name, digest))
        return tuple(result)
    def finish(self, owner):
        self.require(owner)
        if owner._digests() != (("_basic_codes", self._source_sha[0]), ("_basic_scales_le", self._source_sha[1])):
            raise BasicSourceIntegrityError("Basic memory birth did not complete its exact original stream pair")
        self.complete = True
    def close(self):
        if not self.registered and self.retirement_actor is None:
            raise BasicOwnerCleanupPending(self, RuntimeError("memory source retains its actual unregistered child birth"))
        self._admission.close(); self.codes = self.scales = None
        _CUSTODY.discard(self)


def require_basic_substrate_proposal(source, owner):
    original = _PROPOSAL_ORIGINS.get(source) if type(source) is BasicSubstrateProposalSource else None
    if source not in _PROPOSALS or original is None:
        raise TypeError("Basic memory proposal lacks its actual private exact trit source")
    batch, actual, replacement, before = original
    if (source.batch is not batch or source.step is not batch.step or source.owner is not actual or owner is not actual
            or source.replacements is not replacement or source.before is not before or _CURRENT.get() is not batch
            or batch.phase not in ("planning", "applying") or source.step._planning_source not in (None, source)):
        raise BasicSourceIntegrityError("Basic memory proposal changed its actual original source/phase/owner")
    batch.require(); batch.require_owner(owner)
    return source


class BasicSubstrateProposalSource:
    """Source-derived bounded trit replacements; not a floating weight cache."""
    def __init__(self, key, batch, owner, replacements):
        if key is not _KEY: raise TypeError("Basic memory proposals have no caller constructor")
        self.batch, self.step, self.owner = batch, batch.step, owner
        if (type(replacements) is not tuple or not replacements or any(type(group) is not int
                or type(values) is not tuple or not 1 <= len(values) <= 128
                or any(type(value) is not int or value not in (-1, 0, 1) for value in values)
                for group, values in replacements)):
            raise ValueError("Basic memory replacement needs exact bounded plain trit groups")
        self.replacements, self.group_count = replacements, len(replacements)
        self.before, self._seen = owner._canonical_state, set()
        _PROPOSALS.add(self)
        _PROPOSAL_ORIGINS[self] = batch, owner, replacements, self.before
    def descriptors(self):
        require_basic_substrate_proposal(self, self.owner)
        from .basic_group_update import BasicGroupReplacement
        for group, values in self.replacements:
            if group_bit_span(self.owner.layout.weights, group).trits != len(values):
                raise BasicSourceIntegrityError("memory proposal changed its exact actual group extent")
            yield BasicGroupReplacement("weights", group, None)
    def replacement(self, stream, group, spec, span, covering):
        require_basic_substrate_proposal(self, self.owner)
        if stream != "weights" or group in self._seen or self.owner._canonical_state is not self.before:
            raise RuntimeError("Basic memory group cannot be planned twice or from another original pair")
        self._seen.add(group)
        values = next((values for actual, values in self.replacements if actual == group), None)
        if values is None or spec is not self.owner.layout.weights or span.trits != len(values):
            raise ValueError("memory replacement has another actual canonical source geometry")
        return values


class BasicSubstrateReceipt:
    """Privately issued local visibility; never imported/root commit authority."""
    def __init__(self, key, batch, publication, head):
        if key is not _KEY: raise TypeError("memory receipt has no public issuer")
        self.batch, self.publication, self.head, self.token = batch, publication, head, batch._nonce
        self.source_token = batch.snapshot.source_token
        _RECEIPTS.add(self)
    def require(self, snapshot):
        if (self not in _RECEIPTS or self.batch not in _BATCHES or self.batch.snapshot is not snapshot
                or self.token is not self.batch._nonce or self.source_token is not snapshot.source_token
                or snapshot._prefix_receipt is not self or self.head is not snapshot.domain._learning_head
                or self.head is not snapshot._local_head):
            raise BasicSourceIntegrityError("Basic memory local receipt lost its exact Root lineage")
        return self


def require_basic_substrate_receipt(receipt, snapshot):
    if type(receipt) is not BasicSubstrateReceipt or receipt not in _RECEIPTS:
        raise TypeError("memory local frontier has no actual private receipt issuer")
    return receipt.require(snapshot)


def _require_prefix_frontier(snapshot):
    receipt = getattr(snapshot, "_prefix_receipt", None)
    if receipt is None:
        if snapshot._local_head is not None or snapshot.domain._learning_head is not snapshot._before_head:
            raise BasicSourceIntegrityError("Basic initial frontier acquired an unissued local head")
        return
    if type(receipt) is BasicSubstrateReceipt:
        require_basic_substrate_receipt(receipt, snapshot)
        return
    from .basic_brain_growth import BasicBrainGrowthReceipt,require_basic_brain_growth_receipt
    if type(receipt)is BasicBrainGrowthReceipt:
        require_basic_brain_growth_receipt(receipt,snapshot)
        return
    from .basic_router_batch import BasicRouterTickReceipt, _RECEIPTS as router_receipts
    if type(receipt) is not BasicRouterTickReceipt or receipt not in router_receipts:
        raise BasicSourceIntegrityError("Basic frontier is not a privately issued memory/router receipt")
    receipt.require(snapshot)


class BasicSubstrateBatch:
    """Actual metadata/topology join in ONE existing packed byte/RNG fate."""
    def __init__(self, key, snapshot, memory, *, _collection=None):
        if key is not _KEY: raise TypeError("Basic memory beforeimage has no caller issuer")
        self.snapshot, self.domain, self.memory = snapshot, snapshot.domain, require_basic_substrate(memory, snapshot.domain)
        self.thread, self.phase, self.closed = threading.get_ident(), "collecting", False
        self.appended, self.admissions, self.scratch, self.proposals = [], [], [], []
        self._depth, self._callback_depth, self._nonce, self.last = 0, 0, object(), None
        self.before_head, self.before_states = self.domain._learning_head, {}
        if _collection is None:
            self.original_owners = tuple(self.domain._owners.items())
        else:
            from .basic_connected_memory import require_basic_connected_memory_batch
            self.original_owners = require_basic_connected_memory_batch(_collection).original_owners
        self.current_owners = self.original_owners
        memory._require_sealed_metadata()
        self.original_metadata, self.original_admission = memory._metadata_tensor, memory._metadata_admission
        self.original_growth = len(memory._growth_admissions)
        self.before = memory._fresh_digest if self.original_metadata is None else hashlib.sha256(self.original_metadata.numpy().tobytes()).digest()
        self.expected = self.before
        self.images = ()
        _BATCHES.add(self); _CUSTODY.add(self)
        if _collection is None: snapshot._memory = self
        else:
            from .basic_connected_memory import require_basic_connected_memory_batch
            require_basic_connected_memory_batch(_collection).register_child(self)
        # Empty fresh memory has no image owner and no fake learned anchor.
        owners = memory._ordered_owners()
        if self.original_metadata is not None:
            # An empty graph can already have activity DATA, e.g. an epoch.
            # Borrow a real existing domain hash window, never a fake owner.
            owner = owners[0] if owners else self.original_owners[0][1]
            value = self.original_metadata
            alias = value.reshape(-1).view(torch.uint8)
            binding = _connected_binding(memory)
            key = "memory-structure" if binding is None else binding.image_key
            self.images = ((owner, key, value, alias, _tensor_binding(alias), owner._digest(alias)),)
        self.byte_count = sum(alias.numel() for _owner, _key, _value, alias, _binding, _digest in self.images)
    @property
    def step(self): return self.snapshot._step
    def require(self, *, verify_bytes=False):
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(self.snapshot, self.domain)
        if (self not in _BATCHES or self.closed or not _memory_batch_member(self)
                or threading.get_ident() != self.thread or not _memory_member(self.memory, self.domain)):
            raise BasicSourceIntegrityError("Basic memory lost its actual enclosing snapshot/thread")
        require_basic_substrate(self.memory, self.domain)
        if verify_bytes:
            if _state_digest(self.memory._metadata_data()) != self.expected:
                raise BasicSourceIntegrityError("Basic memory topology/activity changed outside its private mutation")
            for owner, _key, _value, alias, binding, digest in self.images:
                if _tensor_binding(alias) != binding or owner._digest(alias) != digest:
                    raise BasicSourceIntegrityError("Basic original memory DATA beforeimage changed")
        return self
    def require_cleanup_current(self, *, verify_bytes=False):
        """Known-fate final checks only; never revive original read custody."""
        from .basic_batch_snapshot import _SNAPSHOTS
        if (self not in _BATCHES or not self.closed or self.snapshot not in _SNAPSHOTS
                or not _memory_batch_member(self) or self.snapshot.domain is not self.domain
                or self.snapshot.phase != "closing" or self.snapshot._fate not in ("accepted", "aborted")
                or self.snapshot._closed or self.domain._batch_snapshot is not self.snapshot
                or self.thread != threading.get_ident() or not _memory_member(self.memory, self.domain)):
            raise RuntimeError("Basic memory closed cleanup lacks its actual same-snapshot known-fate actor")
        require_basic_substrate(self.memory, self.domain)
        if verify_bytes and _state_digest(self.memory._metadata_data()) != self.expected:
            raise BasicSourceIntegrityError("Basic memory changed during final known-fate quota cleanup")
        return self
    def ensure(self):
        self.require()
        from .basic_learning import require_basic_learning_step, _ACTIVE
        step = require_basic_learning_step(self.step)
        if (_ACTIVE.get() is not step or step.source_token is not self.snapshot.source_token
                or step.phase != "collecting" or self.phase != "collecting" or self.domain._batch_snapshot is not self.snapshot):
            raise RuntimeError("Basic memory needs its already-active actual Step, not a new/fabricated beforeimage")
        return self
    @contextmanager
    def mutation(self):
        self.ensure()
        existing = _CURRENT.get()
        if existing not in (None, self): raise RuntimeError("Basic memory cannot borrow another active mutation")
        scratch_before = len(self.scratch)
        token = _CURRENT.set(self); self._depth += 1
        try:
            yield self
            if self._depth == 1:
                self.expected = _state_digest(self.memory._metadata_data())
                self.memory._seal_metadata(self)
                self.expected = _state_digest(self.memory._metadata_data())
                for admission in reversed(self.scratch[scratch_before:]):
                    with self.callback(): admission.close()
                del self.scratch[scratch_before:]
        except BaseException:
            self.step.mark_failed()
            raise
        finally:
            self._depth -= 1; _CURRENT.reset(token)
    @contextmanager
    def callback(self):
        self.require()
        original = _state_digest(self.memory._metadata_data())
        fence = _Fence(tuple(alias for _owner, _key, _value, alias, _binding, _digest in self.images)); fence.enter()
        self._callback_depth += 1
        try:
            from .basic_overlay import basic_overlay_callback
            with basic_overlay_callback(self):
                yield
                if _state_digest(self.memory._metadata_data()) != original:
                    raise BasicSourceIntegrityError("Basic memory callback changed actual source topology/activity")
        finally: self._callback_depth -= 1; fence.close()
    def note_metadata(self):
        if _CURRENT.get() is not self or self._callback_depth or self._depth <= 0 or self.phase != "collecting":
            raise RuntimeError("Basic metadata progression requires its actual lexical mutation, not a callback")
        self.expected = _state_digest(self.memory._metadata_data())
    def admit_scratch(self, amount, purpose):
        if _CURRENT.get() is self and self._depth and self.phase == "collecting" and not self._callback_depth:
            self.note_metadata()
        value = _Admission(self.domain.policy); self.scratch.append(value)
        with self.callback(): value.reserve(amount, purpose)
        return value
    def append(self, role, index, layout, scale, *, copy_receipt=None):
        self.ensure()
        self.note_metadata()
        source = BasicSubstrateBirth(_KEY, self, role, index, layout, scale, copy_receipt=copy_receipt)
        from .basic_router_batch import append_basic_substrate_owner
        owner = append_basic_substrate_owner(self, source)
        if source.owner is not owner or not source.complete or not source.registered:
            raise BasicSourceIntegrityError("Basic memory append lacks its actual complete initializer RETURN")
        return owner
    def record_append(self, source, owner):
        from .basic_router_batch import _MEMORY_RETURNS
        if (source not in self.appended or source.owner is not owner or not source.complete
                or _MEMORY_RETURNS.get(source) is not owner):
            raise TypeError("Basic memory cannot record another actual child constructor")
        source.registered = True
        self.before_states[owner] = owner._canonical_state
        self.current_owners = tuple(self.domain._owners.items())
    def current_inventory(self): return self.current_owners
    def require_owner(self, owner):
        if (self.step.owners.get(owner.owner_id) is not owner or owner not in self.memory._ordered_owners()
                and not any(source.owner is owner and source.registered for source in self.appended)):
            raise TypeError("Basic memory mutation refers to another actual canonical owner")
    def replace(self, owner, start, values):
        self.ensure(); self.require_owner(owner)
        values = tuple(values)
        if not values: return
        if start < 0 or start + len(values) > owner.layout.weights.count:
            raise ValueError("Basic memory replacement exceeds its actual plain owner")
        self.admit_scratch(_safe_bytes(64 * len(values) + 65536), "Basic bounded row/group replacement source")
        replacements = []
        for group in range(start // 128, (start + len(values) + 127) // 128):
            span = group_bit_span(owner.layout.weights, group)
            raw = owner._read_bytes(owner._basic_codes, span.byte_start, span.byte_count)
            rank, current = _group_rank(raw, span), []
            for _index in range(span.trits): rank, digit = divmod(rank, 3); current.append(digit - 1)
            lo, hi = max(start, span.logical_start), min(start + len(values), span.logical_start + span.trits)
            current[lo - span.logical_start:hi - span.logical_start] = values[lo - start:hi - start]
            replacements.append((group, tuple(current)))
        self.expected = _state_digest(self.memory._metadata_data())
        self.before_states[owner] = owner._canonical_state
        self.phase, self.step.phase = "planning", "planning"
        proposal = BasicSubstrateProposalSource(_KEY, self, owner, tuple(replacements))
        self.proposals.append(proposal)
        self._publish((proposal,))
    def _publish(self, proposals):
        from .basic_group_update import prepare_basic_learning_group_update
        with torch.no_grad():
            self.before_head = self.domain._learning_head
            for proposal in proposals: prepare_basic_learning_group_update(proposal.owner, proposal)
            self.phase, self.step.phase = "applying", "applying"
            for index, (tx, _token) in enumerate(self.step._proposals):
                self.step._proposals[index] = tx, self.snapshot.authorize_proposal(self.step, tx)
            for tx, token in self.step._proposals:
                tx.apply(); token.record_local_pair()
            for tx, _token in reversed(self.step._proposals): tx.close()
            self.snapshot.install_rng_after(self.step, self.step.trial_rng_state())
            from .basic_batch_snapshot import _rng_sha
            head = (self.before_head[0] + 1, tuple((name, owner._canonical_state)
                for name, owner in self.step.owners.items()), _rng_sha(self.snapshot._rng_after, self.domain))
            self.snapshot.publish_local(self.step, head)
        receipt = self.snapshot._publication.memory_receipt
        if receipt is None: raise BasicSourceIntegrityError("Basic memory local publication lacks its private typed receipt")
        self.snapshot._publication.close_memory_prefix(receipt)
        self.snapshot._publication = None
        self.step._proposals.clear(); self.snapshot._proposals.clear(); self.proposals.clear()
        self.phase, self.step.phase, self.snapshot.phase = "collecting", "collecting", "learning"
    def before_for(self, tx):
        if not any(actual is tx for actual, _token in self.step._proposals):
            raise TypeError("Basic memory child is not owned by this actual enclosing Step")
        return self.before_states[tx._owner]
    def require_original(self, step):
        if (step is not self.step or step.source_token is not self.snapshot.source_token
                or self.domain._learning_head is not (self.snapshot._local_head or self.snapshot._before_head)):
            raise BasicSourceIntegrityError("Basic memory lost its actual original/current Root lineage")
        _require_prefix_frontier(self.snapshot)
    def is_original(self): return not self.appended and self.expected == self.before and self.last is None
    def publication_before(self, step):
        self.require_original(step)
        return self.domain._learning_head, self.domain._expected_rng, self.snapshot._rng_after, self.snapshot._rng_after_binding
    def prepare_head(self, publication, head):
        from .basic_batch_snapshot import _PUBLICATIONS
        if (publication not in _PUBLICATIONS or publication.source is not self.snapshot or publication.step is not self.step
                or publication.token is not self.snapshot.source_token or publication is not self.snapshot._publication
                or head[0] != publication.before_head[0] + 1):
            raise BasicSourceIntegrityError("Basic memory cannot mint another actual Root publication receipt")
        return BasicSubstrateReceipt(_KEY, self, publication, head)
    def acknowledge_head(self, publication, receipt):
        if (type(receipt) is not BasicSubstrateReceipt or receipt.batch is not self or receipt.publication is not publication
                or receipt.head is not publication.head or self.domain._learning_head is not receipt.head):
            raise BasicSourceIntegrityError("Basic memory local head lost its pre-issued exact receipt")
        self.last = receipt
        self.snapshot._prefix_receipt = receipt
    def require_prefix(self, publication, receipt):
        receipt.require(self.snapshot)
        if publication is not receipt.publication or any(not tx._closed for tx, _token in self.step._proposals):
            raise RuntimeError("Basic memory prefix retains an actual child mutation")
    def verify_outer_head(self, head):
        self.require(verify_bytes=True)
        if getattr(self.snapshot, "_prefix_receipt", None) is None or head is not self.domain._learning_head: return False
        _require_prefix_frontier(self.snapshot)
        return head is self.snapshot._local_head
    def image_entries(self):
        return tuple((owner, key, alias, digest) for owner, key, _value, alias, _binding, digest in self.images)
    def saved_activity(self):
        return basic_substrate_state_tensors(self.domain)
    def image_digest(self, owner, key):
        return next(digest for actual, name, _value, _alias, _binding, digest in self.images if actual is owner and name == key)
    def add_ram_images(self):
        source = self.snapshot
        for owner, key, _value, alias, _binding, digest in self.images:
            copy = alias.clone()
            if owner._digest(copy) != digest: raise BasicSourceIntegrityError("Basic memory original DATA copy changed")
            source._before[owner] += ((key, copy),)
    def disk_tensors(self):
        return {"memory." + key: alias for _owner, key, _value, alias, _binding, _digest in self.images}

    def restore_activity(self, reader):
        """Restore metadata only under the SAME genuine Root-old actor."""
        from .basic_batch_snapshot import _RESTORES
        actor = self.snapshot._restoration
        if actor not in _RESTORES or actor.source is not self.snapshot:
            raise TypeError("Basic memory restoration has no actual enclosing original actor")
        self.expected = self.before
        current = self.memory._metadata_admission
        if current is not None and current is not self.original_admission and current not in self.memory._retired_metadata:
            self.memory._retired_metadata.append(current)
        if self.original_metadata is None:
            self.memory._restore_structure(None, dict(self.original_owners), actor)
        else:
            # Original metadata is immutable while it is retained as a batch
            # image. The common bounded RAM/disk source still proves its hash.
            owner, key, _value, alias, binding, digest = self.images[0]
            if owner._digest(alias) != digest or _tensor_binding(alias) != binding:
                raise BasicSourceIntegrityError("Basic memory lost its original exact structural beforeimage")
            self.memory._restore_structure(alias, dict(self.original_owners), actor)
        self.memory._metadata_tensor, self.memory._metadata_admission = self.original_metadata, self.original_admission
        self.memory._require_sealed_metadata()
    def note_restored_activity(self, owner, key, target, digest):
        entry = next((item for item in self.images if item[0] is owner and item[1] == key), None)
        if entry is None: return False
        if target is not entry[3] or owner._digest(target) != digest:
            raise BasicSourceIntegrityError("Basic memory beforeimage target changed during recovery")
        return True
    def restore_appended(self, actor):
        from .basic_batch_snapshot import _RESTORES
        if actor not in _RESTORES or self.snapshot._restoration is not actor:
            raise TypeError("Basic memory removal needs its exact original Root restoration")
        from .basic_router_batch import retire_basic_substrate_owner
        for source in tuple(reversed(self.appended)):
            if source.owner is None:
                source.retirement_actor = actor; source._admission.close(); _CUSTODY.discard(source)
                continue
            retire_basic_substrate_owner(self, source, actor)
            self.appended.remove(source)
        self.appended.clear(); self.current_owners = tuple(self.domain._owners.items())
    def abort_partial_appends(self, actor):
        from .basic_batch_snapshot import _RESTORES
        from .basic_router_batch import retire_basic_substrate_owner, _MEMORY_RETURNS
        if actor not in _RESTORES or self.snapshot._restoration is not actor:
            raise TypeError("partial memory birth needs its actual enclosing original restoration")
        for source in tuple(reversed(self.appended)):
            owner = source.owner
            returned = owner is not None and _MEMORY_RETURNS.get(source) is owner
            registered = (returned and source.registered and self.domain._owners.get(owner.owner_id) is owner
                and self.step.owners.get(owner.owner_id) is owner)
            if registered: continue
            retire_basic_substrate_owner(self, source, actor)
            self.appended.remove(source)
        self.current_owners = tuple(self.domain._owners.items())
    def finish_restore(self, actor):
        from .basic_batch_snapshot import _RESTORES
        if actor not in _RESTORES or self.snapshot._restoration is not actor:
            raise TypeError("Basic memory finish lacks actual Root-old authority")
        if any(not tx._closed for tx, _token in self.step._proposals):
            raise BasicOwnerCleanupPending(self, RuntimeError("memory child mutation retains actual cleanup custody"))
        self.proposals.clear(); self.last = None; self.phase = "restored"
        for admission in reversed(self.memory._growth_admissions[self.original_growth:]): admission.close()
        del self.memory._growth_admissions[self.original_growth:]
    def close(self):
        if self.closed: return
        if self.snapshot._fate is None:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic memory awaits its actual enclosing Root fate"))
        if self.snapshot._fate == "aborted" and self.appended:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic memory still owns actual appended children"))
        if self.step is not None and any(not tx._closed for tx, _token in self.step._proposals):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic memory retains unretired child publication"))
        for source in self.appended: source.close()
        self.appended.clear()
        # Restore is no longer authorized after the actual enclosing fate.
        # Withdraw our old Tensor aliases before their original quota retires.
        self.images = (); self.original_metadata = self.original_admission = None
        keep = self.memory._metadata_admission
        for admission in tuple(self.memory._retired_metadata):
            if admission is not keep: admission.close()
        self.memory._retired_metadata.clear()
        for admission in reversed(self.admissions + self.scratch): admission.close()
        self.admissions.clear(); self.scratch.clear()
        self.closed = True; _CUSTODY.discard(self)


def _restore_structure(self, tensor, owners, actor):
    """Validated closed topology DATA, adopted only by a genuine restore actor."""
    from .basic_batch_snapshot import _RESTORES
    from .basic_native_state import _GUARDS
    rollback = actor in _RESTORES and actor.source.domain is self.domain and actor.source._restoration is actor
    load = actor in _GUARDS and actor.domain is self.domain and self.domain._restore_guard is actor
    if not load and not rollback:
        from .basic_brain_restore import BasicBrainRestoreSource,require_basic_brain_restore_guard
        if type(actor)is BasicBrainRestoreSource:
            require_basic_brain_restore_guard(actor,self.domain)
            load=self.domain._restore_guard is actor
        connected = _CONNECTED_BINDINGS.get(self)
        if connected is not None and actor is connected.collection.source and not load:
            from .basic_connected_memory import require_basic_connected_memory_restore
            require_basic_connected_memory_restore(self, actor, tensor)
            load = True
    private = (type(actor) is BasicSubstrateNamespace and actor in _NAMESPACE_VIEWS
        and actor.private_domain is self.domain and _namespace_frame_member(actor)
        and actor.namespace.private_domain is self.domain and actor.phase == "preparing")
    if not rollback and not load and not private:
        raise TypeError("Basic memory topology DATA cannot mint live restore authority")
    if tensor is None:
        payload = {"format": FORMAT, "version": VERSION, "dimensions": self.space.dimensions, "seed": self.space.seed,
            "neurons": {}, "assemblies": [], "vectorLocations": [], "assemblyAliases": [], "synapses": [],
            "vectorTiles": [], "edgeTiles": [], "growthEvents": 0, "growthPauses": 0, "stateRevision": 0,
            "vectorRevision": 0, "graphRevision": 0, "neuronGraphRevision": 0, "attentionEpoch": 0,
            "legacyRawActive": False, "activeNeuronIds": [], "recalledAssemblyIds": [], "eligibleSynapseIds": []}
    else:
        if type(tensor) is not torch.Tensor or tensor.dtype != torch.uint8 or tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise TypeError("Basic memory structure must be the actual contiguous CPU U8 source tensor")
        raw = tensor.numpy().tobytes()
        payload = json.loads(raw.decode("utf-8"))
        if _json(payload) != raw: raise ValueError("Basic memory topology JSON is noncanonical or contains nonfinite DATA")
    fields = {"format", "version", "dimensions", "seed", "neurons", "assemblies", "vectorLocations", "assemblyAliases",
        "synapses", "vectorTiles", "edgeTiles", "growthEvents", "growthPauses", "stateRevision", "vectorRevision",
        "graphRevision", "neuronGraphRevision", "attentionEpoch", "legacyRawActive", "activeNeuronIds",
        "recalledAssemblyIds", "eligibleSynapseIds"}
    if (type(payload) is not dict or not fields.issubset(payload) or set(payload) - fields - {"sealedVectorTiles", "sealedEdgeTiles"}
            or payload["format"] != FORMAT or payload["version"] != VERSION
            or type(payload["version"]) is not int or payload["dimensions"] != self.space.dimensions or payload["seed"] != self.space.seed):
        raise ValueError("Basic memory topology has another closed format/version/geometry")
    for name in ("growthEvents", "growthPauses", "stateRevision", "vectorRevision", "graphRevision", "neuronGraphRevision", "attentionEpoch"):
        _integer(payload[name], name)
    if type(payload["legacyRawActive"]) is not bool or type(payload["neurons"]) is not dict:
        raise ValueError("Basic memory topology has another exact activity/node schema")
    vectors, edges = [], []
    for names, role, result, rows, columns in ((payload["vectorTiles"], "vectors", vectors, VECTOR_TILE_ROWS, self.space.dimensions),
            (payload["edgeTiles"], "edges", edges, 1, EDGE_TILE_TRITS)):
        if type(names) is not list: raise ValueError("Basic memory owner order must be an exact DATA list")
        for index, name in enumerate(names):
            binding = _connected_binding(self)
            expected = "memory." + role + ".blocks." + str(index)
            qualified = name if binding is None else binding.owner_name(name, role, index)
            owner = owners.get(qualified)
            if ((binding is None and name != expected) or type(owner) is not BasicPackedOwner or owner.owner_id != qualified
                    or owner.layout != BasicOwnerLayout(rows, columns) or owner._policy is not self.domain.policy
                    or owner._pager is not self.domain.pager):
                raise BasicSourceIntegrityError("Basic memory topology lost its actual exact same-domain plain owner")
            result.append(owner)
    sealed = []
    for name, tiles in (("sealedVectorTiles", vectors), ("sealedEdgeTiles", edges)):
        values = payload.get(name, [])
        if (type(values) is not list or any(type(index) is not int or not 0 <= index < len(tiles) for index in values)
                or values != sorted(set(values))):
            raise ValueError("Basic imported tile availability has another exact bounded DATA shape")
        sealed.append(set(values))
    locations, updates, occupied = {}, {}, set()
    for position, item in enumerate(payload["vectorLocations"]):
        if type(item) is not list or len(item) != 4: raise ValueError("Basic memory row address has another DATA schema")
        key, tile, row, update = item; _identifier(key); _integer(update, "row updates")
        if (key in locations or type(tile) is not int or type(row) is not int or not 0 <= tile < len(vectors)
                or not 0 <= row < VECTOR_TILE_ROWS or (tile, row) in occupied):
            raise ValueError("Basic memory row addresses are aliased, reordered or unowned")
        locations[key], updates[key] = (tile, row), update
        occupied.add((tile, row))
    if {tile for tile, _row in occupied} != set(range(len(vectors))):
        raise ValueError("Basic memory topology has unreferenced actual vector capacity")
    for tile in set(range(len(vectors))) - sealed[0]:
        rows = sorted(row for actual, row in occupied if actual == tile)
        if rows != list(range(len(rows))): raise ValueError("Basic ordinary tile has an unexplained row hole")
    neurons = _RevisionedNodes(payload["neurons"])
    if set(neurons) != set(locations): raise ValueError("Basic memory nodes disagree with their actual row identities")
    for key, record in neurons.items():
        if type(record) is not dict or record.get("id") != key or record.get("neuron_id") != key:
            raise ValueError("Basic memory neuron record lost its exact row identity")
    aliases = payload["assemblyAliases"]
    if type(aliases) is not list or len(set(aliases)) != len(aliases) or not set(aliases).issubset(neurons):
        raise ValueError("Basic assembly aliases must reference unique existing neuron rows")
    assemblies = payload["assemblies"]
    if type(assemblies) is not list or set(aliases) != {record.get("id") for record in assemblies if type(record) is dict}:
        raise ValueError("Basic memory assemblies disagree with the actual row-alias topology")
    for record in assemblies:
        if (type(record) is not dict or type(record.get("neuron_ids")) is not list
                or not set(record["neuron_ids"]).issubset(neurons)):
            raise ValueError("Basic assembly has unowned member-neuron topology")
    contacts, used_lanes = {}, set()
    for position, item in enumerate(payload["synapses"]):
        if type(item) is not list or len(item) != 3: raise ValueError("Basic contact has another exact topology DATA schema")
        key, lane, record = item
        expected_fields = {"id", "source_id", "target_id", "kind", "uses", "last_updated_at"}
        if (type(record) is not dict or set(record) != expected_fields or key in contacts
                or key != record["id"] or type(lane) is not int or not 0 <= lane < len(edges) * EDGE_TILE_TRITS or lane in used_lanes
                or record["source_id"] not in neurons or record["target_id"] not in neurons):
            raise ValueError("Basic contact topology is strengthened, aliased or references absent neurons")
        _identifier(key); _integer(record["uses"], "contact uses")
        contacts[key] = BasicSynapseRecord(self, record, lane)
        used_lanes.add(lane)
    if {lane // EDGE_TILE_TRITS for lane in used_lanes} != set(range(len(edges))):
        raise ValueError("Basic edge capacity differs from its actual sparse topology")
    for tile in set(range(len(edges))) - sealed[1]:
        lanes = sorted(lane % EDGE_TILE_TRITS for lane in used_lanes if lane // EDGE_TILE_TRITS == tile)
        if lanes != list(range(len(lanes))): raise ValueError("Basic ordinary edge tile has an unexplained contact hole")
    for name, allowed in (("activeNeuronIds", neurons), ("recalledAssemblyIds", set(aliases)), ("eligibleSynapseIds", contacts)):
        values = payload[name]
        if type(values) is not list or values != sorted(set(values)) or not set(values).issubset(allowed):
            raise ValueError("Basic memory attention DATA references unowned or duplicate identities")
    # All validation precedes replacing even one live mapping/pointer.
    self.neurons, self.assemblies = neurons, assemblies
    self.neuron_vectors._locations, self.neuron_vectors._updates, self.neuron_vectors._tiles = locations, updates, vectors
    self.neuron_vectors._revision = payload["vectorRevision"]
    self.neuron_vectors._sealed_tiles = sealed[0]
    self.assembly_vectors._members = dict.fromkeys(aliases)
    self.synapses._records, self.synapses._tiles, self.synapses.graph_revision = contacts, edges, payload["graphRevision"]
    self.synapses._sealed_tiles = sealed[1]
    self.neurons.graph_revision = payload["neuronGraphRevision"]
    for name, key in (("growth_events", "growthEvents"), ("growth_pauses", "growthPauses"), ("state_revision", "stateRevision"),
            ("attention_epoch", "attentionEpoch"), ("attention_legacy_raw_active", "legacyRawActive")):
        setattr(self, name, payload[key])
    self.attention_active_neuron_ids = set(payload["activeNeuronIds"])
    self.attention_recalled_assembly_ids = set(payload["recalledAssemblyIds"])
    self.attention_eligible_synapse_ids = set(payload["eligibleSynapseIds"])
    self._maps = self.neurons, self.assemblies, self.neuron_vectors, self.assembly_vectors, self.synapses
    self._assembly_index_source, self._statistical_index_source = None, None
    self._assembly_indexed_count = self._statistical_indexed_count = 0
    self._assembly_by_id.clear(); self._assembly_by_fingerprint.clear()
    self._statistical_pair_index.clear(); self._statistical_atom_index.clear(); self._recall_graph_cache = None


BasicNeuralSubstrate._restore_structure = _restore_structure


class BasicSubstrateNamespace:
    """Actual namespace-owned COW metadata; the original memory never mutates."""
    def __init__(self, key, namespace, private_domain, source, *, _collection_frame=None, _connected_binding=None):
        if key is not _KEY: raise TypeError("Basic memory private views have no caller issuer")
        self.namespace, self.private_domain, self.source_memory = namespace, private_domain, source
        self.source_domain, self.source_root = namespace.original, source._module_root
        self.private_memory, self.phase = None, "preparing"
        self.thread, self._fence, self._admission, self._closing_call = threading.get_ident(), None, None, False
        self.source_tensor, self.source_admission = source._metadata_tensor, source._metadata_admission
        self.source_sha = _state_digest(source._metadata_data())
        self.source_record = source._record()
        self.source_owners = source._ordered_owners()
        _NAMESPACE_VIEWS.add(self); _CUSTODY.add(self)
        if _collection_frame is None: _NAMESPACE_FRAMES[namespace] = self
        else:
            from .basic_connected_memory import require_basic_connected_memory_namespace
            require_basic_connected_memory_namespace(_collection_frame).register_child(self)
        _NAMESPACE_ORIGINS[self] = (namespace, private_domain, self.source_domain, source, self.source_root,
            self.source_tensor, self.source_admission, self.source_sha, self.source_owners, self.thread)
        if self.source_tensor is not None:
            self._fence = _Fence((self.source_tensor,)); self._fence.enter()
        self._admission = _Admission(namespace.policy)
        size = 0 if self.source_tensor is None else self.source_tensor.numel()
        self._admission.reserve(_safe_bytes(16 * size + 16384), "Basic actual private memory topology/activity")
        self.require_source()
        if _connected_binding is None:
            value = BasicNeuralSubstrate(_KEY, private_domain, source.space.dimensions, source.space.seed, source.growth_guard)
        else:
            value = BasicNeuralSubstrate.__new__(BasicNeuralSubstrate)
            _connected_binding.memory = value; _CONNECTED_BINDINGS[value] = _connected_binding
            BasicNeuralSubstrate.__init__(value, _KEY, private_domain, source.space.dimensions,
                source.space.seed, source.growth_guard, _connected_binding=_connected_binding)
        self.private_memory = value
        # Containers are private; leaves are the actual existing COW owners,
        # not copied/converted weights or a second learned model.
        for role, owners in (("vectors", source.neuron_vectors._tiles), ("edges", source.synapses._tiles)):
            container = value._module_root._modules[role]._modules["blocks"]
            for index, owner in enumerate(owners): container.add_module(str(index), owner)
        copied = None if self.source_tensor is None else self.source_tensor.clone()
        self._admission.value = copied
        self.require_source()
        value._restore_structure(copied, dict(private_domain._owners), self)
        value._metadata_tensor = copied
        value._metadata_admission = None if copied is None else self._admission
        value._namespace_attached = True
        value._require_sealed_metadata()
        self.private_root = value._module_root
        prefix = "memory" if _connected_binding is None else _connected_binding.path
        self.private_nodes = {prefix + ("." + name if name else ""): module
            for name, module in self.private_root.named_modules()}
        self.phase = "prepared"
        _NAMESPACE_RETURNS[self] = value, self.private_root, self.private_nodes
        if _collection_frame is not None: _collection_frame.complete_child(self, _connected_binding)
    def require_identity(self):
        original = _NAMESPACE_ORIGINS.get(self)
        if (self not in _NAMESPACE_VIEWS or original is None
                or self.namespace is not original[0] or self.private_domain is not original[1]
                or self.source_domain is not original[2] or self.source_memory is not original[3]
                or self.source_root is not original[4] or self.source_tensor is not original[5]
                or self.source_admission is not original[6] or self.source_sha != original[7]
                or self.source_owners is not original[8] or self.thread != original[9]
                or threading.get_ident() != original[9] or not _namespace_frame_member(self)):
            raise BasicSourceIntegrityError("Basic private memory lost its original pre-admission namespace/source identity")
        returned = _NAMESPACE_RETURNS.get(self)
        if returned is not None and (self.private_memory is not returned[0] or self.private_root is not returned[1]
                or self.private_nodes is not returned[2]):
            raise BasicSourceIntegrityError("Basic private memory replaced its actual completed constructor return")
        return self
    def require_source(self):
        self.require_identity()
        from .basic_training_namespace import require_basic_namespace_preparation
        require_basic_namespace_preparation(self.namespace)
        if (self not in _NAMESPACE_VIEWS or not _namespace_frame_member(self)
                or self.namespace.original is not self.source_domain or self.namespace.private_domain is not self.private_domain
                or self.thread != threading.get_ident() or not _memory_member(self.source_memory, self.source_domain)
                or self.source_memory._module_root is not self.source_root or self.source_memory._metadata_tensor is not self.source_tensor
                or self.source_memory._metadata_admission is not self.source_admission
                or _state_digest(self.source_memory._metadata_data()) != self.source_sha
                or self.source_memory._ordered_owners() != self.source_owners):
            raise BasicSourceIntegrityError("Basic private memory changed its genuine immutable original source")
        return self
    def close(self):
        if self.phase == "closed": return
        self.require_identity()
        namespace, private = self.namespace, self.private_memory
        if (self not in _NAMESPACE_VIEWS or not _namespace_frame_member(self)
                or self.thread != threading.get_ident() or self._closing_call
                or namespace._busy and namespace.phase != "closing"
                or namespace.private_domain is not self.private_domain or self.private_domain._batch_snapshot is not None
                or self.private_domain._learning_step is not None):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic private memory still belongs to an actual live trial/batch"))
        namespace.require_original()
        source = self.source_memory
        if (source._module_root is not self.source_root or source._metadata_tensor is not self.source_tensor
                or _state_digest(source._metadata_data()) != self.source_sha
                or _connected_binding_source_root(source, namespace.original) is not self.source_root
                or namespace.brain is not None and _BY_DOMAIN.get(namespace.original) is source
                    and namespace.brain.__dict__.get("memory") is not source):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic memory original namespace pointers have not actually been restored"))
        from .basic_native_factory import _OWNER_DOMAINS
        if any(_OWNER_DOMAINS.get(owner) is not namespace.original for owner in self.source_owners):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic memory canonical participants still belong to the private namespace"))
        self._closing_call = True  # Before ANY fallible grant/read retirement.
        try:
            connected_frame = _NAMESPACE_FRAMES.get(namespace)
            if private is None and connected_frame is not self:
                from .basic_connected_memory import require_basic_connected_memory_namespace
                private = require_basic_connected_memory_namespace(connected_frame).partial_memory(self)
            elif private is None: private = _BY_DOMAIN.get(self.private_domain)
            if private is not None and private in _SUBSTRATES:
                for read in tuple(private._read_scopes): read.close()
                private.release_paged_recall_scratch(); private._recall_graph_cache = None
                # Actual original owner pointers were restored above; these
                # shared canonical leaves must never be closed by this view.
                for admission in reversed(private._retired_metadata): admission.close()
                private._retired_metadata.clear()
                if private._metadata_admission is not None:
                    private._metadata_admission.close(); private._metadata_admission = None
                for admission in reversed(private._growth_admissions): admission.close()
                private._growth_admissions.clear()
                if private._initial_admission is not None:
                    private._initial_admission.close(); private._initial_admission = None
                private._metadata_tensor = None; private._closed = True
                if _BY_DOMAIN.get(self.private_domain) is private: _BY_DOMAIN.pop(self.private_domain, None)
                _CONNECTED_BINDINGS.pop(private, None); _CUSTODY.discard(private)
            if self._admission is not None: self._admission.close(); self._admission = None
            if self._fence is not None: self._fence.close(); self._fence = None
            self.phase = "closed"; _CUSTODY.discard(self)
            if _NAMESPACE_FRAMES.get(namespace) is self: _NAMESPACE_FRAMES.pop(namespace, None)
        finally: self._closing_call = False


def prepare_basic_substrate_namespace(namespace, private_domain):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    if namespace.private_domain is not private_domain or private_domain._namespace is not namespace:
        raise TypeError("Basic memory view requires its actual original private namespace/domain")
    source = basic_substrate_for_domain(namespace.original)
    if source is None: return None
    if _CONNECTED_BINDINGS.get(source) is not None:
        from .basic_connected_memory import prepare_basic_connected_memory_namespace
        return prepare_basic_connected_memory_namespace(namespace, private_domain)
    source._require_sealed_metadata()
    if namespace in _NAMESPACE_FRAMES: raise RuntimeError("Basic namespace already retains its actual memory view")
    return BasicSubstrateNamespace(_KEY, namespace, private_domain, source)


def retire_basic_substrate_namespace(namespace):
    value = _NAMESPACE_FRAMES.get(namespace)
    if value is not None: value.close()


def basic_substrate_namespace_frame(namespace):
    value = _NAMESPACE_FRAMES.get(namespace)
    if value is not None and type(value) is not BasicSubstrateNamespace:
        from .basic_connected_memory import require_basic_connected_memory_namespace
        return require_basic_connected_memory_namespace(value)
    if value is not None and (value not in _NAMESPACE_VIEWS or value.namespace is not namespace):
        raise TypeError("Basic memory private view has another actual namespace issuer")
    return None if value is None else value.require_identity()


def restore_basic_substrate_state(domain, record, tensor, restore_guard):
    """Adopt verified topology around ALREADY restored same-domain owners."""
    from .basic_native_state import require_basic_restore_guard
    require_basic_restore_guard(restore_guard, domain)
    memory = basic_substrate_for_domain(domain)
    if memory is None: raise TypeError("Basic topology restoration needs its actual freshly issued plain memory")
    if type(record) is not dict or record.get("format") != FORMAT or record.get("version") != VERSION:
        raise ValueError("Basic memory descriptor has another closed format/version")
    if restore_guard.record.get("memory") != record:
        raise BasicSourceIntegrityError("Basic memory descriptor is not from this actual recovered generation")
    if tensor is None:
        memory._restore_structure(None, dict(domain._owners), restore_guard)
    else:
        size = tensor.numel() if type(tensor) is torch.Tensor else 0
        admission = _Admission(domain.policy)
        memory._retired_metadata.append(admission)
        admission.reserve(_safe_bytes(3 * size + 4096), "Basic restored sparse topology DATA custody")
        require_basic_restore_guard(restore_guard, domain)
        memory._restore_structure(tensor, dict(domain._owners), restore_guard)
        admission.value = tensor
        memory._metadata_tensor, memory._metadata_admission = tensor, admission
        memory._retired_metadata.remove(admission)
    memory._require_sealed_metadata()
    if memory._record() != record:
        raise BasicSourceIntegrityError("Basic recovered memory descriptor differs from its actual plain canonical owners/topology")
    return memory


def parse_basic_substrate_record(record, *, module_path="memory"):
    """Validate closed descriptor DATA; no owner/domain/restore capability."""
    if type(module_path) is not str or not re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", module_path):
        raise ValueError("Basic memory descriptor needs its exact qualified DATA namespace")
    fields = {"format", "version", "encoding", "groupTrits", "scaleType", "dimensions", "seed", "neuronVectorRows",
        "assemblyAliases", "synapseCount", "logicalVectorParameters", "logicalSynapseParameters", "learnedPayloadBytes",
        "topologyBytes", "vectorTileRows", "edgeTileTrits", "owners"}
    if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] != VERSION
            or record["encoding"] != BASIC_TERNARY_FORMAT or record["scaleType"] != "F16"
            or type(record["groupTrits"]) is not int or record["groupTrits"] != 128
            or type(record["vectorTileRows"]) is not int or record["vectorTileRows"] != VECTOR_TILE_ROWS
            or type(record["edgeTileTrits"]) is not int or record["edgeTileTrits"] != EDGE_TILE_TRITS):
        raise ValueError("Basic memory descriptor has another exact closed plain format/layout")
    dimensions = _integer(record["dimensions"], "descriptor dimensions", 16)
    _integer(record["seed"], "descriptor seed")
    for name in ("neuronVectorRows", "assemblyAliases", "synapseCount", "logicalVectorParameters",
            "logicalSynapseParameters", "learnedPayloadBytes", "topologyBytes"):
        _integer(record[name], name)
    rows, contacts = record["neuronVectorRows"], record["synapseCount"]
    if (record["assemblyAliases"] > rows or contacts and rows < 2
            or (rows or contacts) and not record["topologyBytes"]):
        raise ValueError("Basic memory descriptor has impossible row/alias/contact/DATA counts")
    if type(record["owners"]) is not list or any(type(owner) is not dict or owner.get("role") not in ("vector", "edge") for owner in record["owners"]):
        raise ValueError("Basic descriptor has another exact actual owner-role list")
    vector_tiles = sum(owner["role"] == "vector" for owner in record["owners"])
    edge_tiles = len(record["owners"]) - vector_tiles
    if (not (rows + VECTOR_TILE_ROWS - 1) // VECTOR_TILE_ROWS <= vector_tiles <= rows
            or not (contacts + EDGE_TILE_TRITS - 1) // EDGE_TILE_TRITS <= edge_tiles <= contacts):
        raise ValueError("Basic descriptor owner count differs from actually allocated tile capacity")
    from .basic_native_factory import BasicMatrixDeclaration
    declarations, payload, logical_vectors, logical_edges = [], 0, 0, 0
    expected = (("vector", "vectors", vector_tiles, VECTOR_TILE_ROWS, dimensions),
        ("edge", "edges", edge_tiles, 1, EDGE_TILE_TRITS))
    cursor = 0
    for role, branch, tiles, height, width in expected:
        for index in range(tiles):
            owner = record["owners"][cursor]; cursor += 1
            name = module_path + "." + branch + ".blocks." + str(index)
            if (type(owner) is not dict or set(owner) != {"name", "rows", "columns", "bias", "role"}
                    or owner["name"] != name or owner["role"] != role or owner["bias"] is not False
                    or type(owner["rows"]) is not int or owner["rows"] != height
                    or type(owner["columns"]) is not int or owner["columns"] != width):
                raise ValueError("Basic memory owner changed its exact source-fixed role/name/shape/order")
            layout = BasicOwnerLayout(height, width)
            declarations.append(BasicMatrixDeclaration(name, layout, 1.))
            payload += layout.payload_bytes
            if role == "vector": logical_vectors += layout.logical_parameters
            else: logical_edges += layout.logical_parameters
    for value, name in ((payload, "learnedPayloadBytes"), (logical_vectors, "logicalVectorParameters"),
            (logical_edges, "logicalSynapseParameters")):
        _integer(value, name)
        if record[name] != value:
            raise ValueError("Basic memory descriptor miscounts actual plain allocated trits/payload")
    return tuple(declarations)


def prepare_restored_basic_substrate(domain, record, restore_guard):
    """Genuine MSS guard issues only empty topology BEFORE deferred leaves."""
    from .basic_native_factory import require_basic_domain
    from .basic_native_state import require_basic_restore_guard
    require_basic_domain(domain)
    require_basic_restore_guard(restore_guard, domain)
    parse_basic_substrate_record(record)
    if (not domain._restoring or domain._restore_guard is not restore_guard
            or restore_guard.record.get("memory") != record or domain in _BY_DOMAIN):
        raise TypeError("Basic empty restored memory lacks its actual selected recovered generation")
    value = BasicNeuralSubstrate(_KEY, domain, record["dimensions"], record["seed"], None)
    # The common deferred factory installs this returned structural namespace
    # and the exact parsed owner declarations; JSON itself cannot create them.
    return value


def bind_restored_basic_substrate_owner(memory, declaration, source, owner, restore_guard):
    """Only a genuine deferred initializer RETURN may join restored topology."""
    from .basic_native_factory import (_DeferredOwnerCustody, _DEFERRED, _CONV_RETURNS,
        _BIRTH, require_basic_domain)
    from .basic_native_state import require_basic_restore_guard
    from .native_core_paging import current_native_core_pager
    domain = require_basic_domain(memory.domain)
    require_basic_restore_guard(restore_guard, domain)
    require_basic_substrate(memory, domain)
    record = restore_guard.record.get("memory")
    recipes = parse_basic_substrate_record(record)
    expected = next((item for item in recipes if item.qualified_name == declaration.qualified_name), None)
    if (expected is None or expected != declaration or type(source) is not _DeferredOwnerCustody or source not in _DEFERRED
            or source.domain is not domain or source.declaration is not declaration or source.owner is not owner
            or _CONV_RETURNS.get(source) is not owner or type(owner) is not BasicPackedOwner
            or owner not in domain._children or owner.layout is not declaration.layout
            or owner.owner_id != declaration.qualified_name or owner._policy is not domain.policy
            or owner._pager is not domain.pager or not owner._native_loading_checkpoint
            or _BIRTH.get() is not domain or current_native_core_pager() is not domain.pager
            or domain._phase != "deferred" or not domain._busy or domain._restore_guard is not restore_guard):
        raise BasicSourceIntegrityError("Basic restored memory needs its actual guard-bound complete deferred constructor return")
    name = declaration.qualified_name
    parts = name.split(".")
    if len(parts) != 4 or parts[0] != "memory" or parts[1] not in ("vectors", "edges") or parts[2] != "blocks":
        raise ValueError("Basic restored memory owner has another closed namespace")
    destination = memory.neuron_vectors._tiles if parts[1] == "vectors" else memory.synapses._tiles
    index = int(parts[3])
    if index != len(destination) or parts[3] != str(index):
        raise ValueError("Basic restored memory tiles must join in declared canonical index order")
    registry = memory._module_root._modules[parts[1]]._modules["blocks"]
    if parts[3] in registry._modules: raise RuntimeError("Basic restored memory refuses to overwrite another actual tile")
    destination.append(owner); registry.add_module(parts[3], owner)
    memory._namespace_attached = True
    return owner


def basic_substrate_lifecycle(method):
    """Existing lifecycle metadata writes join the SAME plain memory batch."""
    def invoke(lifecycle, *args, **kwargs):
        memory = kwargs.get("memory")
        if type(memory) is not BasicNeuralSubstrate:
            return method(lifecycle, *args, **kwargs)
        require_basic_substrate(memory)
        with memory._batch().mutation(): return method(lifecycle, *args, **kwargs)
    invoke.__name__, invoke.__doc__ = method.__name__, method.__doc__
    return invoke


def plain_basic_memory(memory):
    """A typed private origin check, never a saved/string mode marker."""
    return require_basic_substrate(memory) if type(memory) is BasicNeuralSubstrate else None


def prepare_basic_substrate_close(memory, domain):
    """Retire disposable reads first; retain every live domain/owner binding."""
    require_basic_substrate(memory, domain)
    if domain._batch_snapshot is not None or domain._learning_step is not None or domain._namespace is not None:
        raise BasicOwnerCleanupPending(memory, RuntimeError("Basic memory still belongs to an actual unretired batch/fork"))
    if _CURRENT.get() is not None:
        raise RuntimeError("Basic memory close cannot enter an active actual mutation/callback")
    for source in tuple(memory._read_scopes): source.close()
    memory.release_paged_recall_scratch()
    memory._recall_graph_cache = None
    # Returned row activities retain their actual owner's existing output
    # promises. Its explicit close correctly waits while any storage is live.
    for owner in memory._ordered_owners():
        if owner._phase != "closing": owner.retry_cleanup()
    _CLOSE_PREPARED.add(memory)
    return memory


def retire_basic_substrate_metadata(memory, domain):
    """Only AFTER genuine canonical owner close ACKs, retire graph metadata."""
    original = _ORIGINS.get(memory) if type(memory) is BasicNeuralSubstrate else None
    if (memory not in _SUBSTRATES or original is None or original[0] is not domain
            or memory.domain is not domain or threading.get_ident() != original[3]):
        raise TypeError("Basic metadata retirement has another actual memory/domain issuer")
    if memory._closed: return
    if memory not in _CLOSE_PREPARED:
        raise BasicOwnerCleanupPending(memory, RuntimeError("Basic memory recall/source retirement has not completed"))
    if any(not owner._closed or not owner._pager_retired or not owner._buffers_retired
            for owner in memory._ordered_owners()):
        raise BasicOwnerCleanupPending(memory, RuntimeError("Basic learned memory waits for its actual owner close ACKs"))
    try:
        current = memory._metadata_admission
        for admission in reversed(memory._retired_metadata):
            if admission is not current: admission.close()
        memory._retired_metadata.clear()
        if current is not None: current.close(); memory._metadata_admission = None
        for admission in reversed(memory._growth_admissions): admission.close()
        memory._growth_admissions.clear()
        if memory._initial_admission is not None:
            memory._initial_admission.close(); memory._initial_admission = None
        memory._metadata_tensor = None
        memory._closed = True
        if _BY_DOMAIN.get(domain) is memory: _BY_DOMAIN.pop(domain, None)
        _CONNECTED_BINDINGS.pop(memory, None); _CUSTODY.discard(memory)
    except BaseException as error:
        raise BasicOwnerCleanupPending(memory, error) from error


__all__ = ["BasicNeuralSubstrate", "BasicSubstrateBatch", "BasicSubstrateBirth", "BasicSubstrateProposalSource",
    "BasicMemoryReadSource", "require_basic_substrate_read",
    "basic_memory_output_pending",
    "construct_basic_substrate", "require_basic_substrate", "basic_substrate_for_domain", "basic_substrate_owners",
    "basic_substrate_record", "basic_substrate_module_root", "basic_substrate_state_tensors",
    "prepare_basic_substrate_batch", "require_basic_substrate_batch", "current_basic_substrate_batch",
    "require_basic_substrate_birth", "require_basic_substrate_proposal", "require_basic_substrate_receipt",
    "restore_basic_substrate_state", "prepare_basic_substrate_close", "retire_basic_substrate_metadata",
    "parse_basic_substrate_record", "prepare_restored_basic_substrate",
    "bind_restored_basic_substrate_owner",
    "prepare_basic_substrate_namespace", "retire_basic_substrate_namespace", "basic_substrate_namespace_frame",
    "basic_substrate_lifecycle", "plain_basic_memory"]


_BASIC_BEST_WORK_RECALL_METHODS = tuple((field, getattr(BasicNeuralSubstrate, field), getattr(BasicNeuralSubstrate, field).__code__)
    for field in ("recall_vector", "_recall_vector_impl", "_effective_recall_graph", "_metadata_data",
                  "_require_sealed_metadata", "_ordered_owners", "_require_maps"))
from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())




