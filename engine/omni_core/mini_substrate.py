"""Native-paged Mini associative memory, using the ordinary VSA algorithms.

This is a deliberately narrow live component, not a whole-brain checkpoint or
Basic-parity claim. Learned vectors and sparse contacts are canonical LittleBit
owners on the supplied pager; topology records contain no learned coefficients.
Each vector is a one-row rank-one projection and contact pages are one-row
rank-one projections of 128 contacts. These exact small geometries report their
real overhead: they do NOT meet the asymptotic 0.30 BPW target. The column scales
and signs are actual Mini factors, not a second dense/Basic/radix3 authority.

Learning, statistical fields, decay, recall and an enclosing learning scope are
issued here. Unsupported legacy persistence/import APIs fail explicitly. The
existing VSA assembly construction, symbolic cues and recurrent retrieval are
reused unchanged. Decoded rows live only for the current operation.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import MutableMapping
from contextlib import ExitStack, contextmanager, nullcontext
import copy
from itertools import islice
import math
import struct
import threading
import weakref

import torch
from torch.nn import functional as F

from .acceleration import acceleration_enabled
from .mini_littlebit import MiniLayout
from .mini_littlebit_learning import MiniQATLinear, MiniQATPath
from .mini_littlebit_state import freeze_mini_training_state
from .mini_paged_owner import MiniPagedProjection, mini_group_update, mini_row_birth_workspace
from .native_core_paging import NativeCorePager, current_native_core_pager
from .offload import NeuralStateResourcePause, ResourcePolicy
from .vsa import HypervectorSpace, NeuralSubstrate, SubstrateResourcePause, _RevisionedNodes


_KEY = object()
_CONTACTS = 128
_ORIGINS = weakref.WeakKeyDictionary()
_OWNERS = weakref.WeakKeyDictionary()


def _row_state(values):
    """Exact Mini arrays: h[1], g[N], l[1], U[1,1], V[1,N]."""
    row = torch.tensor(values, dtype=torch.float32, device="cpu")
    one = torch.ones(1, dtype=torch.float32, device="cpu")
    signs = torch.where(row >= 0, 1., -1.).reshape(1, -1)
    return MiniQATLinear(MiniQATPath(one, row.abs(), one.clone(), one.reshape(1, 1).clone(), signs))


def _copy_row(state, values):
    row = torch.tensor(values, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        path = state.primary
        path.h.fill_(1); path.l.fill_(1); path.u.fill_(1)
        path.g.copy_(row.abs())
        path.v.copy_(torch.where(row >= 0, 1., -1.).reshape(1, -1))


class _MiniRows:
    """Owner inventory plus bounded transaction candidates, never live row copies."""
    def __init__(self, memory, role, width):
        self.memory, self.role, self.width = memory, role, width
        self.owners = {}

    def read(self, index):
        memory = self.memory
        pending = memory._pending
        key = self.role, index
        if pending is not None and key in pending:
            # Operations within an enclosing transaction must see exactly the
            # eventual published FP16 factors, not their FP32 master beforeimage.
            values = pending[key]
            return struct.unpack(f"<{self.width}e", struct.pack(f"<{self.width}e", *values))
        owner = self.owners[index]
        with owner.inference(pager=memory.pager, workspace_bytes=16 * self.width) as snap:
            return snap.projection.gather((0,))[0]

    def write(self, index, values):
        self.memory._require_learning()
        if len(values) != self.width or not all(math.isfinite(value) for value in values):
            raise ValueError("Mini associative row must match its finite declared geometry")
        key = self.role, index
        size = 4096 + self.width * 64
        memory = self.memory
        if key not in memory._pending:
            memory._admit(size, "Mini associative candidate row")
        elif self.role not in memory._row_replacement_scratch:
            # Only one same-width replacement is alive at a time under the
            # operation lock. Keep its grant until every pending row retires.
            memory._admit(size, "Mini associative candidate row")
            memory._row_replacement_scratch.add(self.role)
        memory._pending[key] = tuple(float(value) for value in values)


class _MiniVectors(MutableMapping):
    def __init__(self, memory):
        self.memory = memory
        self.dimensions = memory.space.dimensions
        self.rows = _MiniRows(memory, "vectors", self.dimensions)
        self._ids, self._updates = {}, {}

    def __len__(self): return len(self._ids)
    def __iter__(self): return iter(self._ids)
    def __contains__(self, key): return key in self._ids

    def __getitem__(self, key):
        row = self.rows.read(self._ids[key])
        return F.normalize(torch.tensor(row, dtype=torch.float32).reshape(1, -1), dim=-1)[0]

    def __setitem__(self, key, value):
        self.memory._require_learning()
        if type(key) is not str or not key:
            raise ValueError("Mini associative row identifier must be nonempty")
        if (not isinstance(value, torch.Tensor) or value.is_complex() or value.dtype == torch.bool
                or value.numel() != self.dimensions or not bool(torch.isfinite(value).all())):
            raise ValueError("Mini associative source must be one finite real neural row")
        self.memory._admit(64 * self.dimensions + 1024, "Mini associative source row")
        raw = F.normalize(value.detach().to(device="cpu", dtype=torch.float32).reshape(1, -1), dim=-1)[0]
        index = self._ids.get(key, len(self._ids))
        self.rows.write(index, tuple(raw.tolist()))
        self._ids[key] = index
        self._updates.setdefault(key, 0)

    def __delitem__(self, key):
        raise NotImplementedError("Mini associative vector deletion has no lifecycle transaction yet")

    def adapt(self, key, target, rate):
        self.memory._require_learning()
        if not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError("Mini associative adaptation rate must be finite in [0,1]")
        previous = self[key]
        self[key] = previous * (1. - rate) + target * rate
        self._updates[key] += 1
        return self[key]

    def update_count(self, key): return self._updates[key]


class _AssemblyVectors(MutableMapping):
    def __init__(self, backing): self.backing, self._members = backing, {}
    def __len__(self): return len(self._members)
    def __iter__(self): return iter(self._members)
    def __contains__(self, key): return key in self._members and key in self.backing
    def __getitem__(self, key):
        if key not in self._members: raise KeyError(key)
        return self.backing[key]
    def __setitem__(self, key, value):
        self.backing[key] = value
        self._members[key] = None
    def __delitem__(self, key):
        self.backing.memory._require_learning()
        del self._members[key]
    def adapt(self, key, target, rate):
        if key not in self._members: raise KeyError(key)
        return self.backing.adapt(key, target, rate)


class _Contact(MutableMapping):
    def __init__(self, backing, key): self.backing, self.key = backing, key
    def __iter__(self): return iter((*self.backing._records[self.key], "effective_weight"))
    def __len__(self): return len(self.backing._records[self.key]) + 1
    def __getitem__(self, name):
        if name == "effective_weight": return self.backing.level(self.key)
        return self.backing._records[self.key][name]
    def __setitem__(self, name, value):
        self.backing.memory._require_learning()
        if name == "effective_weight": self.backing.set_level(self.key, value)
        elif name in ("uses", "last_updated_at"):
            self.backing._records[self.key][name] = value
        else: raise ValueError("Mini contact permits only owned activity metadata edits")
    def __delitem__(self, name):
        raise NotImplementedError("Mini contact fields cannot be deleted")


class _MiniContacts(MutableMapping):
    def __init__(self, memory):
        self.memory, self._records, self._ids = memory, {}, {}
        self.rows = _MiniRows(memory, "edges", _CONTACTS)
    def __len__(self): return len(self._records)
    def __iter__(self): return iter(self._records)
    def __getitem__(self, key):
        if key not in self._records: raise KeyError(key)
        return _Contact(self, key)
    def __setitem__(self, key, value):
        self.memory._require_learning()
        if key in self._records: raise ValueError("Mini contact topology is append-only")
        record = dict(value)
        level = NeuralSubstrate.exact_effective_weight(record.pop("effective_weight"))
        allowed = {"id", "source_id", "target_id", "kind", "uses", "last_updated_at"}
        if set(record) != allowed or record["id"] != key:
            raise ValueError("Mini contacts cannot contain learned shadow coefficients")
        self._ids[key] = len(self._ids)
        self._records[key] = record
        self.set_level(key, level)
    def __delitem__(self, key):
        raise NotImplementedError("Mini contact retirement has no lifecycle transaction yet")
    def level(self, key):
        page, lane = divmod(self._ids[key], _CONTACTS)
        return NeuralSubstrate.exact_effective_weight(self.rows.read(page)[lane])
    def set_level(self, key, value):
        level = NeuralSubstrate.exact_effective_weight(value)
        page, lane = divmod(self._ids[key], _CONTACTS)
        known = page in self.rows.owners or ("edges", page) in self.memory._pending
        row = list(self.rows.read(page)) if known else [0.] * _CONTACTS
        row[lane] = float(level)
        self.rows.write(page, row)


class MiniNeuralSubstrate(NeuralSubstrate):
    """Learned VSA operations whose only durable coefficients are Mini owners."""
    SCHEMA = "mini-neural-substrate-component-1"
    CONNECTION_STRENGTH_LEVELS = 1

    def __init__(self, key, pager, dimensions, seed, growth_guard, name):
        if key is not _KEY: raise TypeError("Mini memory requires its constructor")
        self.pager, self.policy, self.name = pager, pager.shared_resource_policy, name
        self.space = HypervectorSpace(dimensions, seed)
        self.module_root = torch.nn.Module().eval()
        self.module_root.add_module("vectors", torch.nn.Module().eval())
        self.module_root.add_module("edges", torch.nn.Module().eval())
        self.neurons, self.assemblies = _RevisionedNodes(), []
        self.neuron_vectors = _MiniVectors(self)
        self.assembly_vectors = _AssemblyVectors(self.neuron_vectors)
        self.synapses = _MiniContacts(self)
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
        self._last_recall_audit = {}
        self._pending, self._grants = None, None
        self._row_replacement_scratch = set()
        self._admitted_local_contacts = frozenset()
        self._rollback_only = False
        self._operation = threading.RLock()
        self._thread = threading.get_ident()
        self._callback = False
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        _ORIGINS[self] = (pager, self.policy, dimensions, seed, name, self.module_root,
            self.neurons, self.assemblies, self.neuron_vectors, self.assembly_vectors, self.synapses,
            self.module_root.vectors, self.module_root.edges, self.generator)
        _OWNERS[self] = {}

    def _require_learning(self):
        if self._pending is None or self._thread != threading.get_ident() or self._callback:
            raise RuntimeError("Mini associative mutation requires its active learning operation")

    def _admit(self, count, label):
        self._require_learning()
        self._grants.enter_context(self.policy.reserve_ram(max(1, int(count)), label))

    def _check_growth(self, estimated_bytes):
        self._require_learning()
        self._callback = True
        try:
            allowed = self.growth_guard is None or self.growth_guard(int(estimated_bytes))
        finally:
            self._callback = False
        if not allowed: raise SubstrateResourcePause("Mini associative growth reached the actual host reserve")
        self._admit(estimated_bytes, "Mini associative topology growth")

    def _mark_state_changed(self):
        self.state_revision += 1
        self._recall_graph_cache = None

    def _snapshot_metadata(self):
        return copy.deepcopy((dict(self.neurons), self.assemblies,
            self.neuron_vectors._ids, self.neuron_vectors._updates, self.assembly_vectors._members,
            self.synapses._ids, self.synapses._records, self.growth_events, self.growth_pauses,
            self.state_revision, self.neurons.graph_revision, self.attention_epoch, self.attention_legacy_raw_active,
            self.attention_active_neuron_ids, self.attention_recalled_assembly_ids,
            self.attention_eligible_synapse_ids, self._last_recall_audit,
            ("_last_recall_rounds" in self.__dict__, getattr(self, "_last_recall_rounds", None)),
            self.generator.get_state()))

    def _restore_metadata(self, before):
        (nodes, assemblies, vector_ids, updates, members, edge_ids, records,
            self.growth_events, self.growth_pauses, self.state_revision, node_revision, self.attention_epoch,
            self.attention_legacy_raw_active, active, recalled, eligible, self._last_recall_audit,
            (has_rounds, rounds), rng) = before
        self.neurons.clear(); self.neurons.update(nodes)
        # Rebuilding the same tracked dict ticks its revision. The rejected
        # operation must not change the serialized native topology receipt.
        self.neurons.graph_revision = node_revision
        self.assemblies[:] = assemblies
        self.neuron_vectors._ids, self.neuron_vectors._updates = vector_ids, updates
        self.assembly_vectors._members = members
        self.synapses._ids, self.synapses._records = edge_ids, records
        self.attention_active_neuron_ids = active
        self.attention_recalled_assembly_ids = recalled
        self.attention_eligible_synapse_ids = eligible
        if has_rounds:
            self._last_recall_rounds = rounds
        else:
            self.__dict__.pop("_last_recall_rounds", None)
        self.generator.set_state(rng)
        self.invalidate_assembly_index()
        self._recall_graph_cache = None

    def _publish(self):
        births, existing = [], []
        initial_owners = set(self.pager._owners)
        birth_wave = ExitStack() if acceleration_enabled() and current_native_core_pager() is None else None
        workspace = None
        try:
            with birth_wave if birth_wave is not None else nullcontext():
                for (role, index), row in self._pending.items():
                    rows = self.neuron_vectors.rows if role == "vectors" else self.synapses.rows
                    owner = rows.owners.get(index)
                    if owner is None:
                        # One real pager before-image for the already admitted
                        # birth cohort. Every buffer still uses its original
                        # per-buffer RAM/spill lease and validity checks.
                        if birth_wave is not None and not births:
                            birth_wave.enter_context(self.pager.construction())
                            try:
                                workspace = birth_wave.enter_context(mini_row_birth_workspace(self.pager, self.name,
                                    max(self.neuron_vectors.rows.width, self.synapses.rows.width)))
                            except NeuralStateResourcePause as error:
                                if getattr(error, "retirement_owner", None) is not None:
                                    raise
                        layout = MiniLayout(1, rows.width, (1,))
                        owner = MiniPagedProjection(self.pager, name=f"{self.name}.{role}.{index}",
                            layout=layout, has_bias=False,
                            streams=freeze_mini_training_state(layout, _row_state(row)), _birth_workspace=workspace)
                        births.append((rows, index, owner))
                    else: existing.append((owner, row))
            # Finish every potentially fallible structural attachment before
            # the existing owners publish their atomic paired factor update.
            for rows, index, owner in births:
                rows.owners[index] = owner
                self.module_root.get_submodule(rows.role).add_module(str(index), owner)
                _OWNERS[self][rows.role, index] = owner
            if existing:
                with mini_group_update(self.pager, tuple((owner, owner.revision) for owner, _ in existing)) as updates:
                    for update, (_, row) in zip(updates, existing, strict=True):
                        _copy_row(update.training_state, row)
                        update.publish()
        except BaseException:
            for rows, index, owner in reversed(births):
                rows.owners.pop(index, None)
                self.module_root.get_submodule(rows.role)._modules.pop(str(index), None)
                _OWNERS[self].pop((rows.role, index), None)
                self.pager.retire(owner)
            # A failed native constructor can have acquired original pager
            # custody before returning its Python owner to the append actor.
            for owner in tuple(self.pager._owners):
                if owner not in initial_owners and self.pager._owners[owner].name.startswith(self.name + "."):
                    self.pager.retire(owner)
            raise

    @contextmanager
    def learning(self):
        """One graph/factor boundary; an exception discards every candidate row."""
        if self._thread != threading.get_ident():
            raise RuntimeError("Mini associative operations belong to their constructor thread")
        with self._operation, self.pager._lock:
            _require_substrate(self)
            if self._pending is not None:
                self._require_learning()
                try:
                    yield self
                except BaseException:
                    self._rollback_only = True
                    raise
                return
            # Admission precedes the graph before-image, rather than counting
            # a copied graph as uncharged transient Python storage.
            estimate = 16384 + 4096 * (len(self.neurons) + len(self.synapses) + len(self.assemblies))
            with ExitStack() as grants:
                grants.enter_context(self.policy.reserve_ram(estimate, "Mini associative operation before-image"))
                before = self._snapshot_metadata()
                self._pending, self._grants = {}, grants
                try:
                    yield self
                    if self._rollback_only:
                        raise RuntimeError("Mini associative enclosing operation was aborted")
                    self._publish()
                except BaseException:
                    self._restore_metadata(before)
                    raise
                finally:
                    self._pending, self._grants = None, None
                    self._row_replacement_scratch.clear()
                    self._rollback_only = False

    def learn(self, text, kind="knowledge", source="conversation", source_label="",
            retain_source_text=False, importance=.5):
        if retain_source_text:
            raise ValueError("Mini associative component does not retain source text")
        with self.learning():
            return super().learn(text, kind, source, source_label, False, importance)

    def learn_vector(self, *args, **kwargs):
        with self.learning(): return super().learn_vector(*args, **kwargs)

    def recall_vector(self, *args, **kwargs):
        with self.learning(): return super().recall_vector(*args, **kwargs)

    def edit_neuron_by_id(self, *args, **kwargs):
        with self.learning(): return super().edit_neuron_by_id(*args, **kwargs)

    def record_recall_activity(self, *args, **kwargs):
        with self.learning(): return super().record_recall_activity(*args, **kwargs)

    def clear_attention_activity(self, *args, **kwargs):
        with self.learning(): return super().clear_attention_activity(*args, **kwargs)

    def configure_attention_overlay(self, *args, **kwargs):
        with self.learning(): return super().configure_attention_overlay(*args, **kwargs)

    @staticmethod
    def _synapse_strength(record): return abs(record["effective_weight"])
    @staticmethod
    def _synapse_contribution(record): return record["effective_weight"]

    def reinforce_contacts(self, contacts, reinforcement, salience):
        """Apply plain-memory reinforcement through the pending Mini rows."""
        self._require_learning()
        for contact in contacts:
            if type(contact) is not _Contact or contact.backing is not self.synapses:
                raise ValueError("Mini reinforcement cannot borrow a foreign contact")
            activity = self.effective_eligibility(contact)
            sign = self._synapse_contribution(contact)
            if sign and activity > 0:
                self._strengthen_synapse(contact["source_id"], contact["target_id"], contact["last_updated_at"],
                    kind=contact["kind"], amount=sign * .018 * float(salience) * float(reinforcement) * activity)
    @staticmethod
    def _parallel_synapse_records(record): return (record,)

    def effective_eligibility(self, synapse):
        source = self.neurons.get(synapse["source_id"], {})
        target = self.neurons.get(synapse["target_id"], {})
        return min(self.effective_activation(source), self.effective_activation(target))

    def _wire_local_structure(self, neuron_ids, timestamp):
        """Admit exact new contact bytes in bounded slices of the original wire order."""
        self._require_learning()
        try:
            workspace = self.policy.reserve_ram(64 * 1024, "Mini local wiring admission window",
                                                _optional_coalesced=True)
        except NeuralStateResourcePause:
            return super()._wire_local_structure(neuron_ids, timestamp)
        with workspace:
            events = iter(self._local_structure_contacts(neuron_ids))
            while batch := tuple(islice(events, 32)):
                candidates = {f"{source}>{target}:{kind}" for source, target, kind, _ in batch if source != target}
                births = frozenset(key for key in candidates if key not in self.synapses)
                if len(births) > 1:
                    try:
                        self._check_growth(sum(1024 + 4 * len(key) for key in births))
                    except (SubstrateResourcePause, NeuralStateResourcePause):
                        # The ordinary per-contact guard decides what fits;
                        # never drop a planned contact or alter its timing.
                        pass
                    else:
                        self._admitted_local_contacts = births
                try:
                    for source, target, kind, amount in batch:
                        self._strengthen_synapse(source, target, timestamp, kind=kind, amount=amount)
                finally:
                    self._admitted_local_contacts = frozenset()

    def _strengthen_synapse(self, source, target, timestamp, *, kind, amount):
        self._require_learning()
        if source == target: return
        identifier = f"{source}>{target}:{kind}"
        existing = self.synapses.get(identifier)
        direction = 1 if amount > 0 else -1 if amount < 0 else 0
        if existing is None:
            if identifier not in self._admitted_local_contacts:
                self._check_growth(1024 + 4 * len(identifier))
            self.synapses[identifier] = {"id": identifier, "source_id": source, "target_id": target,
                "kind": kind, "uses": 1, "last_updated_at": timestamp, "effective_weight": direction}
            self.growth_events += 1
        else:
            existing["uses"] += 1
            existing["last_updated_at"] = timestamp
            draw = float(torch.rand((), generator=self.generator))
            if draw < min(1., abs(float(amount))):
                existing["effective_weight"] = max(-1, min(1, existing["effective_weight"] + direction))
        self.mark_attention_synapse(identifier)
        self._mark_state_changed()

    def _effective_recall_graph(self):
        # No cached decoded contact coefficient may hide a corrupt owner.
        adjacency, incoming, eligible, inhibitory = defaultdict(list), defaultdict(int), 0, 0
        records = tuple(self.synapses._records.values())
        for page in range((len(records) + _CONTACTS - 1) // _CONTACTS):
            levels = self.synapses.rows.read(page)
            for lane, record in enumerate(records[page * _CONTACTS:(page + 1) * _CONTACTS]):
                level = NeuralSubstrate.exact_effective_weight(levels[lane])
                source, target = record["source_id"], record["target_id"]
                if not level or source not in self.neurons or target not in self.neurons: continue
                adjacency[source].append((target, level)); incoming[target] += 1
                eligible += 1; inhibitory += int(level < 0)
        return adjacency, incoming, eligible, inhibitory

    def learn_statistical(self, *args, **kwargs):
        with self.learning(): return super().learn_statistical(*args, **kwargs)
    def save_sharded(self, *args, **kwargs):
        raise NotImplementedError("Mini associative whole-graph checkpoint is not implemented")
    def tensor_state(self, *args, **kwargs):
        raise NotImplementedError("Mini associative export requires its owned graph checkpoint")
    def enable_paged_vectors(self, *args, **kwargs):
        raise NotImplementedError("Mini vectors already use the native factor pager")
    def decay(self, amount=.002, *, synapses=None):
        amount = float(amount)
        if not math.isfinite(amount) or not 0 <= amount <= 1:
            raise ValueError("Mini associative decay must be finite in [0,1]")
        with self.learning():
            for neuron in self.neurons.values():
                neuron["activation"] *= 1. - amount
                neuron["uncertainty"] = min(1., float(neuron.get("uncertainty", .5))
                    + amount / (1. + max(0, int(neuron.get("exposures", 0)))))
            selected = self.synapses.values() if synapses is None else synapses
            for contact in selected:
                if type(contact) is not _Contact or contact.backing is not self.synapses:
                    raise ValueError("Mini decay requires this substrate's actual owned contact views")
                if contact["effective_weight"] and float(torch.rand((), generator=self.generator)) < amount:
                    contact["effective_weight"] = 0
            self._mark_state_changed()

    def metadata(self, include_records=True):
        """Canonical topology/owner references, not a standalone checkpoint."""
        owners = mini_substrate_owners(self)
        result = {"schema": self.SCHEMA, "dimensions": self.space.dimensions, "seed": self.space.seed,
            "authoritative_memory": "native-paged-mini-littlebit-associative",
            "canonicalPayloadBytes": sum(owner.layout.payload_bytes for _, owner in owners),
            "logicalCoefficients": sum(owner.layout.rows * owner.layout.cols for _, owner in owners),
            "meets030BpwTarget": all(owner.layout.fits_budget for _, owner in owners) if owners else False,
            "growth_events": self.growth_events, "growth_pauses": self.growth_pauses,
            "state_revision": self.state_revision, "cardinality_limit": None,
            "owners": [{"name": name, "rows": owner.layout.rows, "columns": owner.layout.cols,
                "ranks": list(owner.layout.ranks), "payloadBytes": owner.layout.payload_bytes,
                "revision": owner.revision} for name, owner in owners]}
        if include_records:
            count = 16384 + 4096 * (len(self.neurons) + len(self.synapses) + len(self.assemblies))
            with self.policy.reserve_ram(count, "Mini associative metadata readout"):
                result.update(copy.deepcopy({"neurons": list(self.neurons.values()),
                    "assemblies": self.assemblies, "synapses": list(self.synapses._records.values()),
                    "vectorLocations": [[key, index, self.neuron_vectors._updates[key]]
                        for key, index in self.neuron_vectors._ids.items()],
                    "contactLocations": [[key, *divmod(index, _CONTACTS)]
                        for key, index in self.synapses._ids.items()],
                    "assemblyAliases": list(self.assembly_vectors),
                    "attention": self.attention_overlay_metadata(),
                    "rngStateHex": bytes(self.generator.get_state().tolist()).hex()}))
        return result


def construct_mini_substrate(pager, dimensions, *, seed=7, growth_guard=None, name="memory"):
    if type(pager) is not NativeCorePager or type(pager.shared_resource_policy) is not ResourcePolicy:
        raise ValueError("Mini memory requires an actual native pager with its ResourcePolicy")
    if type(dimensions) is not int or dimensions < 16 or type(seed) is not int or not 0 <= seed < 1 << 63:
        raise ValueError("Mini memory requires exact VSA geometry and seed")
    if type(name) is not str or not name or any(owner.name.startswith(name + ".") for owner in pager._owners.values()):
        raise ValueError("Mini memory requires an unused native owner namespace")
    return MiniNeuralSubstrate(_KEY, pager, dimensions, seed, growth_guard, name)


def mini_substrate_owners(memory):
    _require_substrate(memory)
    return tuple((f"{memory.name}.{rows.role}.{index}", owner)
        for rows in (memory.neuron_vectors.rows, memory.synapses.rows)
        for index, owner in rows.owners.items())


def _require_substrate(memory):
    if type(memory) is not MiniNeuralSubstrate:
        raise TypeError("Mini associative owners require an actual Mini substrate")
    original = _ORIGINS.get(memory)
    if original is None:
        raise RuntimeError("Mini associative memory has no issued original closure")
    (pager, policy, dimensions, seed, name, root, nodes, assemblies, vectors, aliases,
        contacts, vector_root, edge_root, generator) = original
    if (memory.pager is not pager or memory.policy is not policy or pager.shared_resource_policy is not policy
            or memory.space.dimensions != dimensions or memory.space.seed != seed or memory.name != name
            or memory.module_root is not root or memory.neurons is not nodes or memory.assemblies is not assemblies
            or memory.neuron_vectors is not vectors or memory.assembly_vectors is not aliases
            or memory.synapses is not contacts or aliases.backing is not vectors
            or memory.generator is not generator
            or tuple(root._modules) != ("vectors", "edges")
            or root.vectors is not vector_root or root.edges is not edge_root
            or root._parameters or root._buffers):
        raise RuntimeError("Mini associative memory changed its original closure")
    actual = {}
    for rows, module in ((vectors.rows, vector_root), (contacts.rows, edge_root)):
        if (rows.memory is not memory or module._parameters or module._buffers
                or tuple(module._modules) != tuple(str(index) for index in rows.owners)):
            raise RuntimeError("Mini associative memory changed its original closure")
        for index, owner in rows.owners.items():
            expected = f"{name}.{rows.role}.{index}"
            if (type(owner) is not MiniPagedProjection or module._modules[str(index)] is not owner
                    or owner not in pager._owners or pager._owners[owner].name != expected
                    or owner._pager is not pager or owner._policy is not policy
                    or owner.layout != MiniLayout(1, rows.width, (1,)) or owner._has_bias
                    or owner._native_core_pager is not pager):
                raise RuntimeError("Mini associative memory changed its original owner closure")
            actual[rows.role, index] = owner
    issued = _OWNERS[memory]
    if actual.keys() != issued.keys() or any(actual[key] is not issued[key] for key in actual):
        raise RuntimeError("Mini associative memory changed its original owner closure")
