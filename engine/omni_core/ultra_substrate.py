"""The actual native memory substrate with an explicit Ultra26 profile.

The native neuron/assembly/association algorithms remain the one memory path.
Only the explicitly constructed Ultra owner uses26-level sparse contacts and
packed sign2/strength5/resistance4 VSA rows. It has a separate durable format;
old native16 state, derived indexes, and checkpoints are never auto-migrated.
Store snapshots stream bounded records/rows rather than building a float or
whole-substrate byte copy. The full brain host coordinator is intentionally
not enabled by this module.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager, ExitStack
from functools import wraps
import hashlib
import json
import math
import struct
import threading

from .vsa import NeuralSubstrate, _RevisionedNodes, _RevisionedSynapses
from .packed_vsa_vectors import PackedTernaryVectorView
from .ultra_vsa_vectors import UltraPackedTernaryVectors
from .ultra_paged_vsa_vectors import UltraPagedVsaVectors
from .ultra_state_store import UltraStateStore, ByteSource, VerifiedBlob
from .ultra_temporal import ResourceHooks
from .ultra_substrate_graph import UltraPackedSynapses
from .ultra_connections import UltraConnectionMatrix
from .ultra_substrate_topology import UltraAssemblyRecords, COMPOSITION_FIELDS
from .weighted_substrate_state import (pack_strengths, validate_strengths, strength_at,
    synapse_inspection_fields)


FORMAT = "omni-ultra-neural-substrate"
VERSION = 2
_U64 = struct.Struct("<Q")
_GRAPH_BATCH = 256
_MAX_RECORD_BYTES = 16 * 1024 * 1024


class _InternalLease:
    def __init__(self, owner, lease): self.owner, self.lease = owner, lease
    def release(self):
        if self.owner._admitting: raise RuntimeError("Ultra substrate release callback reentered")
        self.owner._admitting = True
        try: self.lease.release()
        finally: self.owner._admitting = False


class _InternalResources:
    def __init__(self, owner, resources): self.owner, self.resources = owner, resources
    def acquire(self, size, purpose):
        if self.owner._admitting: raise RuntimeError("Ultra substrate admission callback reentered")
        self.owner._admitting = True
        try: return _InternalLease(self.owner, self.resources.acquire(size, purpose))
        finally: self.owner._admitting = False


def _native_activity(method):
    @wraps(method)
    def guarded(owner, *args, **kwargs):
        with owner._lock:
            if owner.__dict__.get("_ultra_episode_recovery_required", False):
                raise RuntimeError("Ultra substrate requires reloading its last committed source boundary")
            backend = getattr(owner.resources, "backend", None)
            bundle = getattr(owner, "_paged_authority", None)
            cache = getattr(bundle, "cache", None)
            activity = getattr(bundle, "attention", None) or getattr(owner, "_attention", None)
            if (owner._closed or owner._busy or owner._admitting or getattr(owner.pool, "_in_callback", False)
                    or getattr(backend, "_callback", False) or getattr(cache, "_admitting", False)
                    or owner._retired or owner._retired_vectors
                    or activity is not None and (activity._retired or activity._pending)):
                raise RuntimeError("Ultra substrate activity is closed or reentered during snapshot/admission")
            return method(owner, *args, **kwargs)
    return guarded


def _json(value):
    def default(item):
        if isinstance(item, Mapping): return dict(item)
        raise TypeError("Ultra snapshot value is not closed JSON")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=default).encode()
def _unjson(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result: raise ValueError("Ultra substrate duplicate record key")
            result[key] = value
        return result
    try:
        result = json.loads(raw, object_pairs_hook=pairs)
        if _json(result) != raw: raise ValueError("Ultra substrate record is not canonical/finite")
        return result
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise ValueError("Ultra substrate record JSON is malformed/deeply nested") from error


def _split(parts, chunk_bytes):
    for part in parts:
        if type(part) is not bytes: raise ValueError("Ultra substrate source must yield bytes")
        for offset in range(0, len(part), chunk_bytes): yield part[offset:offset + chunk_bytes]


def _parameter_json_parts(value, chunk_bytes):
    """Canonical topology JSON with bounded string escaping, not whole dumps."""
    if type(value) is str:
        yield b'"'
        step = max(1, chunk_bytes // 24)
        for offset in range(0, len(value), step):
            raw = json.dumps(value[offset:offset + step], ensure_ascii=False)[1:-1].encode()
            yield from _split((raw,), chunk_bytes)
        yield b'"'
    elif isinstance(value, (list, tuple)):
        yield b"["
        for index, item in enumerate(value):
            if index: yield b","
            yield from _parameter_json_parts(item, chunk_bytes)
        yield b"]"
    elif type(value) is dict:
        yield b"{"
        for index, key in enumerate(sorted(value)):
            if type(key) is not str: raise ValueError("Ultra parameter topology keys must be text")
            if index: yield b","
            yield from _parameter_json_parts(key, chunk_bytes); yield b":"
            yield from _parameter_json_parts(value[key], chunk_bytes)
        yield b"}"
    elif value is None or type(value) in (int, bool): yield _json(value)
    else: raise ValueError("Ultra parameter topology contains a non-structural value")


class _Reader:
    def __init__(self, blob, resources):
        if type(blob) is not VerifiedBlob: raise ValueError("Ultra substrate restore requires verified lazy byte refs")
        self.remaining, self.chunks, self.buffer = blob.size, iter(blob.iter_chunks()), b""
        self.resources = resources
    def take(self, count):
        if type(count) is not int or not 0 <= count <= self.remaining or count > _MAX_RECORD_BYTES:
            raise ValueError("Ultra substrate field exceeds its closed bounded record window")
        output = bytearray()
        while len(output) < count:
            if not self.buffer: self.buffer = next(self.chunks)
            amount = min(count - len(output), len(self.buffer))
            output.extend(self.buffer[:amount]); self.buffer = self.buffer[amount:]
        self.remaining -= count
        return bytes(output)
    def u64(self): return _U64.unpack(self.take(8))[0]
    def close(self):
        self.buffer = b""
        close = getattr(self.chunks, "close", None)
        if callable(close): close()


class UltraSubstrateCleanupError(RuntimeError):
    def __init__(self, owner, *, committed):
        self.retirement_owner, self.committed = owner, committed
        self.pending_retirements = len(owner._retired)
        super().__init__(f"Ultra substrate cleanup retains {self.pending_retirements} reservations; committed={committed}")


class UltraSubstrateCandidateError(RuntimeError):
    """Private candidate work committed internally, but was never adopted."""
    def __init__(self, owner, cause):
        self.retirement_owner, self.committed = owner, False
        self.candidate_committed = bool(getattr(cause, "committed", False))
        self.pending_retirements = len(owner._retired) + len(owner._retired_vectors)
        self.operation_error = cause
        super().__init__("Ultra memory candidate was not published: " + str(cause))


class UltraNeuralSubstrate(NeuralSubstrate):
    SCHEMA = "ultra-neural-substrate-1"
    CONNECTION_STRENGTH_LEVELS = 26
    VECTOR_CLASS = UltraPackedTernaryVectors
    PAGED_VECTOR_CLASS = UltraPagedVsaVectors
    SYNAPSE_CLASS = UltraPackedSynapses
    _ultra_native_substrate = True

    def __init__(self, dimensions=256, seed=7, growth_guard=None, *, owner_id, resources=None, pool=None):
        if type(owner_id) is not str or not owner_id or len(owner_id) > 1024:
            raise ValueError("Ultra substrate needs its explicit bounded allocation owner")
        if type(dimensions) is not int or dimensions < 16 or type(seed) is not int:
            raise ValueError("Ultra substrate dimensions/seed are invalid")
        self.owner_id, self.resources = owner_id, resources or ResourceHooks()
        self.pool = pool
        self._paged_authority = None
        self._attention = None
        self._lock, self._retired, self._growth_leases = threading.RLock(), deque(), []
        self._busy, self._closed, self._metadata, self._admitting = True, False, None, False
        self._parameter_capability = None
        self._internal_resources, self._retired_vectors = _InternalResources(self, self.resources), deque()
        try:
            self._metadata = self._internal_resources.acquire(16384, "Ultra native substrate owner metadata")
            def checked_growth(size):
                if self._admitting: raise RuntimeError("Ultra substrate growth callback reentered")
                self._admitting = True
                try: return growth_guard(size)
                finally: self._admitting = False
            super().__init__(dimensions, seed, checked_growth if growth_guard is not None else None)
            self.assemblies = UltraAssemblyRecords(self)
            self.neuron_vectors.resources = self._internal_resources
            from .ultra_substrate_activity import UltraAttentionOverlay
            self._attention = UltraAttentionOverlay(self)
            for name in _ATTENTION_FIELDS: self.__dict__.pop(name, None)
        finally: self._busy = False

    def _new_synapse_mapping(self):
        return UltraPackedSynapses(resources=self._internal_resources, pool=self.pool)

    def decay(self, amount=0.002, *, synapses=None):
        """Retire transient activity without age-based learned weakening.

        The inherited native16 maintenance rule spends eligibility against a
        contact's sign and eventually reduces its strength even without an
        observed error. Ultra reserves those learned changes for actual local
        credit, explicit forgetting, or retention-approved refinement. Timing
        traces and firing activity can still cool between observations.
        """
        amount = float(amount)
        if not math.isfinite(amount):
            raise ValueError("Ultra activity decay must be finite")
        amount = max(0.0, min(amount, 1.0))
        if not amount:
            return
        from .paged_neuron_metadata import PagedNeuronMetadata
        if isinstance(self.neurons, PagedNeuronMetadata):
            self.neurons.decay(amount, activity_only=True)
        else:
            for neuron in self.neurons.values():
                neuron["activation"] *= 1.0 - amount
        selected = self.synapses.values() if synapses is None else synapses
        changed_traces = False
        for synapse in selected:
            timing = float(synapse.get("eligibility", 0.0) or 0.0)
            cooled = max(-1.0, min(1.0, timing * (1.0 - amount * 0.1)))
            if cooled != timing:
                synapse["eligibility"] = cooled
                changed_traces = True
        if self.neurons or changed_traces:
            self._mark_state_changed()

    def _check_growth(self, estimated_bytes):
        if self._closed: raise RuntimeError("Ultra substrate is closed")
        from .ultra_private_recall import private_recall_admission
        private = private_recall_admission(self, estimated_bytes)
        if private is not None: return private
        super()._check_growth(estimated_bytes)
        # SQLite/page owners admit actual bounded metadata/record writes.
        # A corpus-sized resident metadata escrow is not retained as well.
        if self._paged_authority is not None: return
        # This conservative reservation follows the real native growth guard.
        # It is not an exact Python heap/OS residency measurement.
        lease = self._internal_resources.acquire(max(1, int(estimated_bytes)), "Ultra sparse substrate growth metadata")
        self._growth_leases.append((lease, max(1, int(estimated_bytes))))

    @contextmanager
    def _phase(self):
        with self._lock:
            if self.__dict__.get("_ultra_episode_recovery_required", False):
                raise RuntimeError("Ultra substrate requires reloading its last committed source boundary")
            if self._closed or self._busy or self._admitting or self._retired or getattr(self.pool, "_in_callback", False):
                raise RuntimeError("Ultra substrate is closed/reentered or awaiting cleanup")
            self._busy = True
            try: yield
            finally: self._busy = False

    def generation_signature(self):
        return (self.owner_id, self.space.dimensions, self.space.seed, self.state_revision,
            self.neurons.graph_revision, self.synapses.graph_revision, self.neuron_vectors.current_snapshot(),
            self.synapses.state_revision,
            len(self.neurons), len(self.assemblies), len(self.synapses), self._activity().signature())

    def _activity(self):
        return self._paged_authority.attention if self._paged_authority is not None else self._attention

    def configure_attention_overlay(self, epoch, overlay):
        self._activity().configure(epoch, overlay)

    def attention_overlay_metadata(self):
        from .ultra_substrate_activity import KINDS, FIELDS
        activity = self._activity(); header = activity.header()
        with self._snapshot_window(8192 + sum(header["counts"].values()) * 4096,
                "Ultra explicit native attention metadata export"):
            result = dict(format="omni-substrate-attention-overlay", formatVersion=1,
                epoch=header["epoch"], legacyRawActive=header["legacyRawActive"])
            result.update((field, sorted(activity.identifiers(kind))) for kind, field in zip(KINDS, FIELDS))
            return result

    def clear_attention_activity(self, next_epoch):
        from .ultra_substrate_activity import KINDS, FORMAT as ATTENTION_FORMAT, VERSION as ATTENTION_VERSION
        current = self._activity().header()
        if type(next_epoch) is not int or next_epoch <= current["epoch"]: raise ValueError("attention epoch must increase")
        self._activity().restore(dict(format=ATTENTION_FORMAT, version=ATTENTION_VERSION, epoch=next_epoch,
            legacyRawActive=False, counts=dict.fromkeys(KINDS, 0)), ())
        self._last_recall_audit = dict(rule="effective-ternary-recurrent-settling", exactTernaryContribution=True,
            latentMagnitudeUsed=False, settledRounds=0, inhibitoryEdges=0, inhibitorySignals=0, suppressedAssemblies=0)
        self._last_recall_rounds = 0
        return dict(activatedNeurons=current["counts"]["neuron"], recalledAssemblies=current["counts"]["assembly"],
            eligibilityTraces=current["counts"]["synapse"], legacyRawActive=int(current["legacyRawActive"]))

    def mark_attention_neuron(self, identifier):
        if not self.attention_legacy_raw_active and identifier: self._activity().add("neuron", str(identifier))
    def mark_attention_assembly(self, identifier):
        if not self.attention_legacy_raw_active and identifier: self._activity().add("assembly", str(identifier))
    def mark_attention_synapse(self, identifier):
        if not self.attention_legacy_raw_active and identifier: self._activity().add("synapse", str(identifier))

    @_native_activity
    def learn_contextual_episode(self, **evidence):
        from .ultra_contextual_episodes import admit_contextual_episode
        return admit_contextual_episode(self, **evidence)

    @_native_activity
    def recall_contextual_episode(self, cue, **options):
        from .ultra_contextual_episodes import recall_contextual_episode
        return recall_contextual_episode(self, cue, **options)

    def _validate_closure(self):
        self._validate_packed_vector_identity()
        for identifier, record in self.neurons.items():
            if type(identifier) is not str or not identifier or record.get("id") != identifier:
                raise ValueError("Ultra neuron identity differs")
        for identifier, record in self.synapses.items():
            if record.get("id") != identifier or record.get("source_id") not in self.neurons or record.get("target_id") not in self.neurons:
                raise ValueError("Ultra sparse contact has a missing/mismatched endpoint")
            self._synapse_contribution(record)
            if "latent_weight" in record: raise ValueError("Ultra graph cannot retain a float learned weight shadow")
            for key in ("eligibility", "plasticity", "stability", "last_updated_at"):
                value = record.get(key, 0)
                if type(value) not in (int, float) or not math.isfinite(value): raise ValueError("Ultra graph control is nonfinite")
            if type(record.get("uses", 0)) is not int or record.get("uses", 0) < 0: raise ValueError("Ultra graph use counter is invalid")
            root = record.get("parallel_count")
            if root is not None:
                for _contact in self._parallel_synapse_records(record): pass

    def inventory(self):
        rows = self.neuron_vectors.parameter_accounting()
        graph = self.synapses.inventory()
        paging = None if self._paged_authority is None else self._paged_authority.cache.inventory()
        activity = self._activity().inventory()
        return dict(ownerId=self.owner_id, format=FORMAT, version=VERSION, strengthLevels=26,
            neuronCount=len(self.neurons), assemblyCount=len(self.assemblies), synapseCount=len(self.synapses),
            vectorState=rows, vectorPackedLearnedBytes=rows["learnedBytes"],
            graphState=graph, graphPackedSignBytes=graph["packedSignBytes"], graphPackedStrengthBytes=graph["packedStrengthBytes"],
            liveGraphAuthority="packed sign2/strength5/resistance4 blocks with derived record views",
            graphControlsAreNativeFloatActivity=True,
            metadataReserveBytes=(16384 if self._metadata is not None else 0) + sum(size for _lease, size in self._growth_leases)
                + (0 if paging is None else paging["metadataReserveBytes"]) + activity["metadataReserveBytes"], metadataPaging=paging,
            attentionState=activity,
            conservativeMetadataReservations=True, attentionOverlayPagingIntegrated=paging is not None,
            processRssMeasured=False, fullHostLifecycleIntegrated=False)

    def inspect_synapses(self):
        for identifier, record in self.synapses.items():
            yield {"id": identifier, "sourceId": record["source_id"], "targetId": record["target_id"],
                **synapse_inspection_fields(record, strength_levels=26)}

    def _record_parts(self, records):
        from .ultra_substrate_paging import _json_bound
        for record in records:
            lease = self._internal_resources.acquire(8192 + _json_bound(record) * 2,
                "Ultra bounded snapshot record encoding")
            try:
                raw = _json(dict(record))
                if len(raw) > _MAX_RECORD_BYTES: raise ValueError("Ultra record needs a larger explicitly admitted window")
                yield _U64.pack(len(raw)); yield raw
            finally:
                self._retired.append(lease); self._cleanup(committed=False)

    @contextmanager
    def _snapshot_window(self, size, purpose):
        lease = self._internal_resources.acquire(size, purpose)
        try: yield
        finally:
            self._retired.append(lease); self._cleanup(committed=False)

    def _snapshot_scratch_bytes(self):
        # Allocate ordering arrays/JSON metadata only after admitting them.
        # This is conservative cooperative escrow, not measured Python RSS.
        extra = len(self.synapses._blocks) * 256
        return 4 * _MAX_RECORD_BYTES + 65536 + extra

    def _graph_parts(self):
        from .ultra_substrate_paging import _json_bound
        source = iter(self.synapses.values())
        while True:
            group = []
            for _ in range(_GRAPH_BATCH):
                try: group.append(next(source))
                except StopIteration: break
            if not group: return
            with self._snapshot_window(8192 + sum(_json_bound(record) for record in group) * 2,
                    "Ultra bounded snapshot contact encoding"):
                metadata = [{**{key: value for key, value in record.items() if key not in ("effective_weight", "connection_strength")},
                    "_ultraSlot": self.synapses.slot(record["id"])} for record in group]
                raw = _json(metadata)
                if len(raw) > _MAX_RECORD_BYTES: raise ValueError("Ultra graph shard exceeds its admitted record window")
                signs = bytearray([0x55]) * ((len(group) + 3) // 4)
                for index, record in enumerate(group):
                    code = self.exact_effective_weight(record["effective_weight"]) + 1
                    signs[index // 4] = (signs[index // 4] & ~(3 << (index % 4 * 2))) | code << (index % 4 * 2)
                strengths = pack_strengths((self._synapse_strength(record) for record in group), strength_levels=26)
                yield struct.pack("<QQ", len(group), len(raw)); yield raw; yield bytes(signs); yield strengths

    def _vector_parts(self, vectors=None):
        vectors = self.neuron_vectors if vectors is None else vectors
        for identifier in vectors:
            if isinstance(vectors, UltraPackedTernaryVectors):
                matrix = vectors.matrix(identifier)
                size = matrix.packed_authoritative_bytes + matrix.accounting()["parallelEndpointBytes"] + 128
            else:
                with vectors._transaction() as connection:
                    value = connection.execute("SELECT LENGTH(packed) FROM paged_vector_rows WHERE vector_id=?", (identifier,)).fetchone()
                    if value is None: raise ValueError("Ultra snapshot vector row disappeared")
                    size = int(value[0])
            if size > _MAX_RECORD_BYTES + 128: raise ValueError("Ultra vector needs a larger explicitly admitted row window")
            with self._snapshot_window(8192 + size * 8 + len(identifier) * 4, "Ultra bounded snapshot packed row"):
                encoded, payload = identifier.encode(), vectors.row_payload(identifier)
                yield struct.pack("<QQQ", len(encoded), len(payload), vectors.update_count(identifier))
                yield encoded; yield payload

    def iter_learned_chunks(self, *, chunk_bytes=65536):
        """Logical durable state only, not float activity or derived caches.

        Host callers must hold the substrate's mutation boundary. Logical IDs,
        counters, exact learned rows, graph strengths and native graph controls
        are included in deterministic native insertion order. Temporary node
        firing/attention fields are excluded from the learned fingerprint.
        """
        if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 16 * 1024 * 1024: raise ValueError("Ultra fingerprint chunk is invalid")
        yield from _split((_json({"format": FORMAT, "version": VERSION, "dimensions": self.space.dimensions,
            "seed": self.space.seed, "graphGeometry": {"nextSlot": self.synapses.next_slot,
                "blockContacts": self.synapses.block_contacts, "allocatedBlocks": self.synapses.allocated_blocks()}}),), chunk_bytes)
        def records():
            for record in self.neurons.values():
                yield {key: value for key, value in record.items() if key not in ("activation", "last_fired_at")}
        for label, parts in ((b"neurons", self._record_parts(records())), (b"assemblies", self._record_parts(self.assemblies)),
                             (b"contacts", self._graph_parts()), (b"vectors", self._vector_parts())):
            yield from _split((label,), chunk_bytes)
            yield from _split(parts, chunk_bytes)
        yield from _split((b"graph-packed",), chunk_bytes)
        yield from self.synapses.iter_packed_chunks(chunk_bytes=chunk_bytes)

    @contextmanager
    def _learned_phase(self):
        """Lock order: substrate -> graph -> resident vectors / SQLite cache.

        Public activity, direct packed updates and owned topology mutation are
        fenced before yielding a capability or invoking any admission callback.
        This is a learned-parameter observer, not a full-state checkpoint.
        """
        with ExitStack() as stack:
            stack.enter_context(self._lock)
            graph = self.synapses
            stack.enter_context(graph._lock)
            vectors = self.neuron_vectors
            cache = getattr(vectors, "_owner_cache", None)
            if cache is not None: stack.enter_context(cache._lock)
            elif isinstance(vectors, UltraPackedTernaryVectors): stack.enter_context(vectors._lock)
            if (self._closed or self._busy or self._admitting or self._parameter_capability is not None
                    or self._retired or graph._busy or graph._retired
                    or cache is not None and (cache._depth or cache._admitting or cache._accounting_failed)):
                raise RuntimeError("Ultra substrate parameter observation requires quiescence")
            token = object()
            self._parameter_capability, self._busy, graph._busy = token, True, True
            resident = isinstance(vectors, UltraPackedTernaryVectors)
            if resident:
                if vectors._busy or vectors._retired or vectors._closed:
                    self._parameter_capability, self._busy, graph._busy = None, False, False
                    raise RuntimeError("Ultra resident vectors are not quiescent")
                vectors._busy = True
            try:
                yield token
            finally:
                try: stack.close()
                finally:
                    if resident: vectors._busy = False
                    self._parameter_capability, self._busy, graph._busy = None, False, False

    def _install_paging_bundle(self, bundle, *, expected_regions, expected_signature, capability=None):
        """One callback-free root CAS after a complete candidate is verified."""
        from .ultra_substrate_paging import UltraPagingBundle, _ResidentRetirement
        if type(bundle) is not UltraPagingBundle or bundle.cache.owner_id != self.owner_id:
            raise ValueError("Ultra paging needs its exact typed allocation owner")
        if not self._busy or self._closed or self._paged_authority is not None:
            raise RuntimeError("Ultra paging publication needs an unpublished quiescent owner")
        if capability is not None: self._parameter_token(capability)
        current = tuple(getattr(self, name) for name in _REGIONS)
        if any(left is not right for left, right in zip(current, expected_regions)) or self.generation_signature() != expected_signature:
            raise RuntimeError("Ultra memory changed before paging root publication")
        # All allocating/retirement staging happens before the pointer swap.
        retired = _ResidentRetirement(self, current, tuple(self._growth_leases), self._attention)
        queue = deque(self._retired); queue.append(retired)
        self.invalidate_assembly_index()
        self._weighted_representation_cache = self._recall_graph_cache = None
        self._retired = queue
        self._growth_leases = []
        self._paged_authority = bundle
        self._attention = None
        for name in _REGIONS: self.__dict__.pop(name, None)
        bundle.cache._published = True

    @property
    def paging_binding(self):
        bundle = self._paged_authority
        return None if bundle is None else _unjson(_json(bundle.cache.binding))

    def pin_metadata_reader(self):
        bundle = self._paged_authority
        if bundle is None: raise RuntimeError("Ultra memory has no paged metadata generation")
        with self._lock: return bundle.cache.pin_reader()

    def _parameter_token(self, capability):
        if capability is None or capability is not self._parameter_capability or not self._busy:
            raise RuntimeError("Ultra parameter bytes need the exact live learned-phase capability")

    def _parameter_signature(self, capability):
        """Bounded raw reference/code/topology guard, excluding transient state."""
        self._parameter_token(capability)
        digest = hashlib.sha256()
        def add(value):
            for part in _parameter_json_parts(value, 4096): digest.update(part)
            digest.update(b"\0")
        add((id(self.neurons), id(self.neuron_vectors), id(self.synapses), id(self.assemblies), self.space.dimensions))
        vectors = self.neuron_vectors
        if isinstance(vectors, UltraPackedTernaryVectors):
            for identifier, (matrix, _counter, _lease) in vectors._entries.items():
                add((identifier, id(matrix), *(id(getattr(matrix, role)) for role in ("signs", "strengths", "resistance")),
                    id(matrix.parallel), *(id(getattr(matrix.parallel, role)) for role in ("endpoints", "signs", "strengths", "resistance"))))
                if any(type(getattr(matrix, role)) is not bytes for role in ("signs", "strengths", "resistance")):
                    raise ValueError("Ultra resident learned streams must remain immutable bytes")
        else:
            cache = getattr(vectors, "_owner_cache", None)
            add((cache.cache_id, cache._verify(cache._connection)) if cache is not None else vectors.current_snapshot())
        for index, block in self.synapses._blocks.items():
            matrix = block.matrix
            add((index, id(matrix), id(getattr(matrix, "_streams", None))))
            if type(matrix) is not UltraConnectionMatrix: continue
            for role in ("signs", "strengths", "resistance"):
                raw = getattr(matrix, role)
                if type(raw) is not bytes: raise ValueError("Ultra graph learned streams must be immutable")
                add((role, id(raw), len(raw)))
        for identifier, record in self.synapses.items():
            add((identifier, self.synapses.slot(identifier), record["source_id"], record["target_id"], record.get("kind", "associates")))
        for record in self.assemblies:
            add((record.get("id"), record.get("assembly_neuron_id", record.get("id")),
                tuple((field, record.get(field, ())) for field in COMPOSITION_FIELDS)))
        return digest.hexdigest()

    def _iter_parameter_chunks(self, *, capability, chunk_bytes=65536):
        """Actual learned values/topology only; no counters or activity fields."""
        self._parameter_token(capability)
        if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 1024 * 1024: raise ValueError("Ultra parameter transfer window invalid")
        from .ultra_connections import UltraConnectionMatrix
        from . import ultra_vsa_row
        def frame(value):
            size = sum(len(part) for part in _parameter_json_parts(value, chunk_bytes))
            yield _U64.pack(size)
            yield from _parameter_json_parts(value, chunk_bytes)
        @contextmanager
        def row(identifier):
            if isinstance(self.neuron_vectors, UltraPackedTernaryVectors):
                yield self.neuron_vectors.matrix(identifier); return
            # A single very wide/repeated SQLite row can exceed the transfer
            # window. Admit its exact decode/copy envelope before asking the
            # row provider to materialize it; do not call chunking a RAM cap.
            with self.neuron_vectors._transaction() as connection:
                value = connection.execute("SELECT LENGTH(packed) FROM paged_vector_rows WHERE vector_id=?", (identifier,)).fetchone()
                if value is None: raise ValueError("Ultra parameter vector row disappeared")
                size = int(value[0])
            lease = self._internal_resources.acquire(8192 + size * 8 + self.space.dimensions * 64,
                "Ultra parameter SQLite row decode scratch")
            try:
                yield ultra_vsa_row.row_matrix(self.neuron_vectors.row_payload(identifier), self.space.dimensions)
            finally: self._retire_parameter_reservation(lease)
        def parts():
            yield from frame({"format": "omni-ultra-substrate-parameters", "version": 1,
                "dimensions": self.space.dimensions, "strengthCodebook": list(range(1, 27)), "resistanceBits": 4})
            for identifier in self.neuron_vectors:
                yield from frame(("vector", identifier))
                with row(identifier) as matrix:
                    for role in ("signs", "strengths", "resistance"):
                        raw = getattr(matrix, role); yield _U64.pack(len(raw)); yield raw
                    yield _U64.pack(len(matrix.parallel))
                    for contact in matrix.parallel.iter_contacts():
                        yield struct.pack("<QQbBB", contact.contact_id, contact.column, contact.sign, contact.strength, contact.resistance)
            for identifier, record in self.synapses.items():
                slot = self.synapses.slot(identifier); index, position = divmod(slot, self.synapses.block_contacts)
                contact = self.synapses._blocks[index].matrix.contact(0, position)
                yield from frame(("contact", identifier, slot, record["source_id"], record["target_id"], record.get("kind", "associates")))
                yield struct.pack("<bBB", contact.sign, contact.strength, contact.resistance)
            for ordinal, record in enumerate(self.assemblies):
                yield from frame(("assembly", ordinal, record.get("id"), record.get("assembly_neuron_id", record.get("id")),
                    tuple((field, record.get(field, ())) for field in COMPOSITION_FIELDS)))
        cache = getattr(self.neuron_vectors, "_owner_cache", None)
        with ExitStack() as reads:
            if cache is not None: reads.enter_context(cache.transaction())
            before = self._parameter_signature(capability)
            try: yield from _split(parts(), chunk_bytes)
            finally:
                if self._parameter_signature(capability) != before:
                    raise RuntimeError("Ultra substrate raw learned state/topology changed during observation")

    def _retire_parameter_reservation(self, lease):
        """Checksum-only cleanup; no neural write was committed by this lease."""
        self._retired.append(lease)
        self._cleanup(committed=False)

    def _capture(self, chunk_bytes):
        self._validate_closure()
        signature = self.generation_signature()
        sources = {"neurons": lambda: self._record_parts(self.neurons.values()),
            "assemblies": lambda: self._record_parts(self.assemblies), "synapses": self._graph_parts, "vectors": self._vector_parts,
            "graphPacked": lambda: self.synapses.iter_packed_chunks(chunk_bytes=chunk_bytes),
            "attentionIDs": lambda: self._activity().parts()}
        blobs = {}
        for name, parts in sources.items():
            size = sum(len(part) for part in parts())
            def chunks(source=parts):
                if self.generation_signature() != signature: raise ValueError("Ultra substrate changed during snapshot")
                yield from _split(source(), chunk_bytes)
                if self.generation_signature() != signature: raise ValueError("Ultra substrate changed during snapshot")
            blobs[name] = ByteSource(size, chunks)
        return dict(format=FORMAT, version=VERSION, owner=self.owner_id, dimensions=self.space.dimensions,
            seed=self.space.seed, zeroDeadband=self.neuron_vectors.zero_deadband,
            growthEvents=self.growth_events, growthPauses=self.growth_pauses, stateRevision=self.state_revision,
            attention=self._activity().header(), counts={"neurons": len(self.neurons), "assemblies": len(self.assemblies),
                "synapses": len(self.synapses), "vectors": len(self.neuron_vectors)},
            graphGeometry={"nextSlot": self.synapses.next_slot, "blockContacts": self.synapses.block_contacts,
                "allocatedBlocks": list(self.synapses.allocated_blocks())}, blobs=blobs)

    def save(self, store, revision):
        if type(store) is not UltraStateStore or store.owner_scope != self.owner_id:
            raise ValueError("Ultra substrate checkpoint must use its exact owner-scoped store")
        from .ultra_state_store import UltraStateCommitUncertain
        with self.save_boundary() as boundary:
            try: pointer = boundary.save(store, revision)
            except UltraStateCommitUncertain:
                boundary.mark_committed()
                raise
            boundary.mark_committed()
            return pointer

    def save_boundary(self, *, _before_fence=None):
        """Hold the complete typed memory closure through its parent CAS."""
        from .ultra_substrate_checkpoint import UltraSubstrateSaveBoundary
        return UltraSubstrateSaveBoundary(self, _before_fence=_before_fence)

    def _restore_prepaid_mutation(self, snapshot):
        """Trusted same-object root swap; no callbacks/admission after plan."""
        from .ultra_substrate_mutation import UltraSubstrateMutationSnapshot
        if type(snapshot) is not UltraSubstrateMutationSnapshot or snapshot.owner is not self:
            raise ValueError("Ultra memory rollback needs its exact canonical beforeimage owner")
        with self._lock:
            graph, cache = self.synapses, self._paged_authority.cache
            with graph._lock, cache._lock:
                if (self._closed or self._busy or self._admitting or graph._busy or cache._depth or cache._admitting
                        or self._parameter_capability is not None or self.__dict__.get("_ultra_mutation_snapshot") is not snapshot):
                    raise RuntimeError("Ultra same-object source rollback awaits actual quiescence")
                self._busy, graph._busy = True, True
                try:
                    fields = snapshot._publication(self)
                    # All references, control copies and retirement custody
                    # already exist. No file read, reserve, release or user
                    # callback lies between this root write and acknowledgement.
                    snapshot._remove_absent_controls(self)
                    self.__dict__.update(fields)
                    snapshot.prepared = None
                    snapshot.recovery_restored = True
                    self._paged_authority.cache._published = True
                finally: self._busy, graph._busy = False, False

    @classmethod
    def load(cls, store, pointer=None, *, resources=None, growth_guard=None, pool=None,
             paged_cache_parent=None, reserve_spill=None, cancelled=None):
        if type(store) is not UltraStateStore: raise ValueError("Ultra substrate restore needs a strict state store")
        state = store.load(pointer, lazy=True)
        fields = {"format", "version", "owner", "dimensions", "seed", "zeroDeadband", "growthEvents", "growthPauses", "stateRevision", "attention", "counts", "graphGeometry", "blobs"}
        if type(state) is not dict or set(state) != fields or state["format"] != FORMAT or type(state["version"]) is not int or state["version"] != VERSION or state["owner"] != store.owner_scope:
            raise ValueError("Ultra substrate format/owner closure differs")
        names = {"neurons", "assemblies", "synapses", "vectors"}
        if type(state["counts"]) is not dict or set(state["counts"]) != names or type(state["blobs"]) is not dict or set(state["blobs"]) != names | {"graphPacked", "attentionIDs"}:
            raise ValueError("Ultra substrate shard closure differs")
        if any(type(value) is not int or value < 0 for value in state["counts"].values()): raise ValueError("Ultra counts are invalid")
        blobs = tuple(state["blobs"].values())
        if any(type(blob) is not VerifiedBlob or blob.store is not store for blob in blobs):
            raise ValueError("Ultra substrate restore has a foreign/unverified source leaf")
        actual_pointer = blobs[0].pointer
        if any(blob.pointer != actual_pointer for blob in blobs):
            raise ValueError("Ultra substrate records come from different committed generations")
        geometry = state["graphGeometry"]
        if type(geometry) is not dict or set(geometry) != {"nextSlot", "blockContacts", "allocatedBlocks"} or geometry["blockContacts"] != 256:
            raise ValueError("Ultra graph geometry/profile differs")
        result = cls(state["dimensions"], state["seed"], growth_guard, owner_id=state["owner"], resources=resources, pool=pool)
        readers, cache = [], None
        try:
            result.neuron_vectors.zero_deadband = float(state["zeroDeadband"])
            if not math.isfinite(result.neuron_vectors.zero_deadband) or not 0 <= result.neuron_vectors.zero_deadband < 1: raise ValueError("Ultra deadband invalid")
            if paged_cache_parent is not None:
                from .ultra_substrate_paging import UltraMetadataCache, UltraPagingBundle
                binding = dict(format="omni-ultra-metadata-source", version=1, owner=result.owner_id,
                    profile=cls.SCHEMA, kind="checkpoint", source=actual_pointer.record(),
                    signature=actual_pointer.manifest_sha256, contentSha256=actual_pointer.manifest_sha256,
                    counts=state["counts"])
                cache = UltraMetadataCache(paged_cache_parent, result.owner_id, result.space.dimensions,
                    result.space.seed, binding, resources=result._internal_resources, reserve_spill=reserve_spill,
                    zero_deadband=result.neuron_vectors.zero_deadband, cancelled=cancelled)
                bundle = UltraPagingBundle.create(cache, source=result, resources=result._internal_resources, pool=pool)
                with result._phase():
                    result._install_paging_bundle(bundle, expected_regions=tuple(getattr(result, name) for name in _REGIONS),
                        expected_signature=result.generation_signature())
                result._cleanup(committed=False)
                cache._published = False  # candidate is not yet returned to its caller
            @contextmanager
            def window(size):
                if cancelled is not None and cancelled(): raise InterruptedError("Ultra substrate restore cancelled")
                if result._paged_authority is None:
                    result._check_growth(size)
                    yield
                else:
                    # The final records remain on disk. Admit only one decode
                    # window, not an ever-growing resident corpus escrow.
                    lease = result._internal_resources.acquire(size, "Ultra paged restore bounded decode window")
                    try: yield
                    finally:
                        result._retired.append(lease); result._cleanup(committed=False)
            for kind in ("neurons", "assemblies"):
                reader = _Reader(state["blobs"][kind], result.resources); readers.append(reader)
                seen = set() if result._paged_authority is None else None
                for _ in range(state["counts"][kind]):
                    length = reader.u64()
                    with window(8192 + length * 16):
                        record = _unjson(reader.take(length))
                        if type(record) is not dict or type(record.get("id")) is not str or not record["id"]:
                            raise ValueError("Ultra record identities are invalid/duplicated")
                        identifier = record["id"]
                        if seen is not None:
                            if identifier in seen: raise ValueError("Ultra record identities are invalid/duplicated")
                            seen.add(identifier)
                        elif (kind == "neurons" and identifier in result.neurons
                              or kind == "assemblies" and result.assemblies.get_by_id(identifier) is not None):
                            raise ValueError("Ultra record identities are invalid/duplicated")
                        if kind == "neurons": result.neurons[identifier] = record
                        else: result.assemblies.append(record)
                if reader.remaining: raise ValueError("Ultra record count does not close")
            reader = _Reader(state["blobs"]["synapses"], result.resources); readers.append(reader)
            observed = 0
            while reader.remaining:
                count, length = reader.u64(), reader.u64()
                if not 1 <= count <= _GRAPH_BATCH: raise ValueError("Ultra graph batch size invalid")
                with window(8192 + length * 16 + count * 256):
                    records = _unjson(reader.take(length))
                    signs, strengths = reader.take((count + 3) // 4), reader.take((count * 5 + 7) // 8)
                    from .packed_vsa_vectors import _validate_packed_row
                    _validate_packed_row(signs, count); validate_strengths(strengths, count, strength_levels=26)
                    if type(records) is not list or len(records) != count: raise ValueError("Ultra graph metadata count differs")
                    for index, record in enumerate(records):
                        if type(record) is not dict or "effective_weight" in record or "connection_strength" in record or type(record.get("id")) is not str or record["id"] in result.synapses:
                            raise ValueError("Ultra graph contains duplicate/float shadow state")
                        record["effective_weight"] = ((signs[index // 4] >> (index % 4 * 2)) & 3) - 1
                        record["connection_strength"] = strength_at(strengths, index, strength_levels=26)
                        slot = record.pop("_ultraSlot", None)
                        result.synapses.set_at_slot(record["id"], record, slot=slot)
                observed += count
            if observed != state["counts"]["synapses"]: raise ValueError("Ultra graph count differs")
            result.synapses.restore_geometry(next_slot=geometry["nextSlot"], allocated_blocks=geometry["allocatedBlocks"])
            reader = _Reader(state["blobs"]["graphPacked"], result.resources); readers.append(reader)
            for expected_index in geometry["allocatedBlocks"]:
                with window(8192 + geometry["blockContacts"] * 128):
                    index, width = reader.u64(), reader.u64()
                    if index != expected_index or width != geometry["blockContacts"]:
                        raise ValueError("Ultra graph packed block order/geometry differs")
                    streams = tuple(reader.take((width * bits + 7) // 8) for bits in (2, 5, 4))
                    result.synapses.restore_packed_block(index, UltraConnectionMatrix(1, width, *streams))
            if reader.remaining: raise ValueError("Ultra graph packed byte closure differs")
            reader = _Reader(state["blobs"]["vectors"], result.resources); readers.append(reader)
            for _ in range(state["counts"]["vectors"]):
                identifier_bytes, payload_bytes, counter = reader.u64(), reader.u64(), reader.u64()
                with window(8192 + identifier_bytes * 4 + payload_bytes * 8):
                    identifier = reader.take(identifier_bytes).decode()
                    result.neuron_vectors.append_row_payload(identifier, reader.take(payload_bytes), counter)
            if reader.remaining: raise ValueError("Ultra vector count differs")
            for record in result.assemblies: result.assembly_vectors.link(record["id"])
            for key, field in (("growthEvents", "growth_events"), ("growthPauses", "growth_pauses"), ("stateRevision", "state_revision")):
                if type(state[key]) is not int or state[key] < 0: raise ValueError("Ultra substrate counter invalid")
                setattr(result, field, state[key])
            attention = state["attention"]
            from .ultra_substrate_activity import KINDS, _header as attention_header
            attention_header(attention)
            reader = _Reader(state["blobs"]["attentionIDs"], result.resources); readers.append(reader)
            def members():
                while reader.remaining:
                    code = reader.take(1)[0]
                    length = reader.u64()
                    if code >= len(KINDS) or not 1 <= length <= 2048: raise ValueError("Ultra attention membership frame is invalid")
                    with result._snapshot_window(4096 + length * 8, "Ultra attention restore ID frame"):
                        yield KINDS[code], reader.take(length).decode()
            result._activity().restore(attention, members())
            result._validate_closure()
            if result._paged_authority is not None:
                result._paged_authority.validate()
                result._paged_authority.cache._published = True
            return result
        except BaseException as error:
            from .ultra_substrate_paging import UltraMetadataCache
            from .ultra_substrate_graph import _Retirement
            failed_cache = getattr(error, "retirement_owner", None)
            if cache is None and type(failed_cache) is UltraMetadataCache: cache = failed_cache
            if cache is not None and (result._paged_authority is None or result._paged_authority.cache is not cache):
                result._retired.append(_Retirement(cache, "close"))
            try: result.close()
            except BaseException as cleanup:
                cleanup.operation_error = error
                raise UltraSubstrateCandidateError(result, cleanup) from cleanup
            if getattr(error, "committed", False):
                raise UltraSubstrateCandidateError(result, error) from error
            raise
        finally:
            for reader in readers: reader.close()

    def recall_vector(self, cue, *, workspace_slots=None, record_activity=True, cancelled=None):
        from .ultra_sql_scratch import _SourceCancellation
        if cancelled is not None:
            cancelled = _SourceCancellation(self, cancelled)
        return super().recall_vector(cue, workspace_slots=workspace_slots,
            record_activity=record_activity, cancelled=cancelled)

    def _prepare_paged_recall_graph(self, reserve=None, *, cancelled=None):
        previous = getattr(self, "_paged_recall_graph", None)
        graph = super()._prepare_paged_recall_graph(reserve, cancelled=cancelled)
        if previous is not None and previous[1] is not graph:
            from .paged_recall_graph import PagedRecallGraph
            from .ultra_substrate_graph import _Retirement
            if type(previous[1]) is not PagedRecallGraph:
                raise TypeError("Ultra derived graph retirement has a foreign owner")
            action = _Retirement(previous[1], "close")
            self._retired.append(action)
            self._cleanup(committed=False)
        return graph

    def _recall_vector_paged(self, cue, *, workspace_slots, record_activity, cancelled=None):
        bundle = self._paged_authority
        if bundle is None: raise ValueError("Ultra recurrent paging needs its complete typed memory root")
        with bundle.cache.transaction() as connection:
            maximum_row = int(connection.execute("SELECT COALESCE(MAX(LENGTH(packed)),0) FROM paged_vector_rows").fetchone()[0])
            maximum_record = int(connection.execute("SELECT COALESCE(MAX(LENGTH(record_json)),0) FROM assembly_records").fetchone()[0])
        page = self.assemblies.page_size
        # One bounded packed page, one exact row decode/repeat accumulator,
        # one metadata/readout record and live cue/output activity vectors.
        # This spans both scorer passes and their consumers, not merely the
        # provider's shorter SQL fetch transaction.
        size = (65536 + page * (maximum_row * 8 + 2048) + maximum_row * 16
            + maximum_record * 16 + self.space.dimensions * 128)
        with self._snapshot_window(size, "Ultra complete bounded paged recall activity"):
            previous = bundle.cache.cancelled
            bundle.cache.cancelled = cancelled
            try:
                result = super()._recall_vector_paged(cue, workspace_slots=workspace_slots,
                    record_activity=record_activity, cancelled=cancelled)
                state = getattr(self, "_last_recall_paged_state", None)
                if state is not None and state._file_owner is not None: state._file_owner.set_cancelled(None)
                return result
            finally: bundle.cache.cancelled = previous

    def enable_paged_assemblies(self, *args, **kwargs):
        raise ValueError("Ultra assembly metadata needs its explicit profile-aware host adapter; native16 cache is not reused")

    def enable_paged_vectors(self, *args, **kwargs):
        with self._phase():
            previous = self.neuron_vectors
            result = super().enable_paged_vectors(*args, **kwargs)
            if previous is not self.neuron_vectors: self._retired_vectors.append(previous)
            self._cleanup()
            return result

    def save_sharded(self, *args, **kwargs):
        raise ValueError("Ultra uses save(UltraStateStore,revision), not native16 shard manifests")
    @classmethod
    def load_sharded(cls, *args, **kwargs):
        raise ValueError("Ultra uses load(UltraStateStore), not native16 shard manifests")
    @classmethod
    def from_state(cls, *args, **kwargs):
        raise ValueError("Ultra uses owner-scoped streaming restore, not native16 state")

    def _cleanup(self, *, committed=True):
        while self._retired_vectors:
            try:
                self._retired_vectors[0].retry_cleanup(); self._retired_vectors[0].close()
            except BaseException as cause:
                error = UltraSubstrateCleanupError(self, committed=committed)
                error.pending_retirements += len(self._retired_vectors)
                raise error from cause
            self._retired_vectors.popleft()
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause: raise UltraSubstrateCleanupError(self, committed=committed) from cause
            self._retired.popleft()
    def retry_cleanup(self):
        with self._lock:
            if self._busy or self._admitting or getattr(self.pool, "_in_callback", False): raise RuntimeError("cannot retry active Ultra substrate")
            if hasattr(self, "neuron_vectors") and callable(getattr(self.neuron_vectors, "retry_cleanup", None)): self.neuron_vectors.retry_cleanup()
            if self._paged_authority is not None:
                self._paged_authority.cache.retry_cleanup()
                self._paged_authority.synapses.retry_cleanup()
                self._paged_authority.attention.retry_cleanup()
            elif self._attention is not None: self._attention.retry_cleanup()
            self._cleanup()
    def close(self):
        with self._lock:
            if self._busy or self._admitting or getattr(self.pool, "_in_callback", False): raise RuntimeError("cannot close an active Ultra substrate")
            self._closed = True
            mutation = self.__dict__.get("_ultra_mutation_snapshot")
            if mutation is not None: mutation.close()
            if self._paged_authority is not None:
                self.release_paged_recall_scratch()
                bundle, self._paged_authority = self._paged_authority, None
                self._retired.append(bundle)
                # Region descriptors must remain closed, not fall back to an
                # old resident corpus after detaching the single root.
                self.__dict__.update((name, None) for name in _REGIONS)
            elif self._attention is not None:
                self._attention.close(); self._attention = None
            vectors = getattr(self, "neuron_vectors", None)
            if callable(getattr(vectors, "close", None)): vectors.close()
            graph = getattr(self, "synapses", None)
            if type(graph) is UltraPackedSynapses: graph.retry_cleanup(); graph.close()
            if getattr(self, "neurons", None) is not None: self.neurons.clear()
            if isinstance(getattr(self, "assemblies", None), UltraAssemblyRecords): list.clear(self.assemblies)
            self._retired.extend(lease for lease, _size in self._growth_leases); self._growth_leases.clear()
            if self._metadata is not None: self._retired.append(self._metadata); self._metadata = None
            self._cleanup()


_REGIONS = ("neurons", "neuron_vectors", "assemblies", "assembly_vectors", "synapses")
def _region_property(name):
    def get(owner):
        bundle = owner.__dict__.get("_paged_authority")
        if bundle is not None: return getattr(bundle, name)
        try: return owner.__dict__[name]
        except KeyError: raise AttributeError(name) from None
    def set(owner, value):
        bundle = owner.__dict__.get("_paged_authority")
        if bundle is not None:
            if value is not getattr(bundle, name):
                raise RuntimeError("Ultra paged regions can only change through a complete root publication")
        else: owner.__dict__[name] = value
    return property(get, set)
for _region_name in _REGIONS:
    setattr(UltraNeuralSubstrate, _region_name, _region_property(_region_name))

_ATTENTION_FIELDS = ("attention_epoch", "attention_legacy_raw_active", "attention_active_neuron_ids",
    "attention_recalled_assembly_ids", "attention_eligible_synapse_ids")
def _attention_property(name, index):
    def get(owner):
        activity = owner._activity()
        if activity is None:
            try: return owner.__dict__[name]
            except KeyError: raise AttributeError(name) from None
        if index < 2: return activity.scalar_state()[index]
        return activity.views[index - 2]
    def set(owner, value):
        if owner._activity() is not None: raise RuntimeError("Ultra attention changes require its complete configure/clear API")
        owner.__dict__[name] = value
    return property(get, set)
for _index, _name in enumerate(_ATTENTION_FIELDS):
    setattr(UltraNeuralSubstrate, _name, _attention_property(_name, _index))


# The native implementations remain the algorithms. These Ultra-only public
# boundaries serialize normal activity and prevent reserve/snapshot callbacks
# from initiating another mutation. Nested native calls are still permitted.
for _method_name in ("learn", "learn_vector", "learn_statistical", "recall_vector", "decay",
                     "edit_neuron_by_id", "clear_attention_activity", "configure_attention_overlay",
                     "mark_attention_neuron", "mark_attention_assembly", "mark_attention_synapse",
                     "_strengthen_synapse", "_adapt_assembly_vector"):
    setattr(UltraNeuralSubstrate, _method_name, _native_activity(UltraNeuralSubstrate.__dict__.get(_method_name, getattr(NeuralSubstrate, _method_name))))


from .exact_prefix_reuse import register_native_pure_helpers as _register_wave_substrate_helpers
_register_wave_substrate_helpers(globals())
