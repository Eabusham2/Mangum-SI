"""Prepared, read-only regional recall for a joined Mini decoder wave.

The owner admits one bounded set of immutable packed assembly readouts and
derived edges. Workers run the original resident VSA arithmetic with private
diagnostics; they never enter a Mini learner or touch its factor pagers.
"""
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from threading import Lock, get_ident
from types import MappingProxyType

import torch
from torch.nn import functional as F

from .acceleration import acceleration_enabled
from .generation_invocation import current_generation_invocation
from .mini_connected_memory import MiniConnectedMemory, _check_cancelled, _finite_vector, _quiescent_memory
from .mini_lookahead_source import best_work_mini_projection_sources
from .mini_paged_owner import _WEIGHTS, _bytes_view, _digest
from .mini_substrate import mini_substrate_owners
from .offload import MIB, ResourcePolicy
from .operation_auto_registry import PRIVATE_OPERATION
from .vsa import HypervectorSpace, NeuralSubstrate


class _PackedAssemblyRows(Mapping):
    def __init__(self, packed, stopped):
        self._packed, self._stopped = packed, stopped

    def __len__(self): return len(self._packed)
    def __iter__(self): return iter(self._packed)

    def __getitem__(self, key):
        _check_cancelled(self._stopped)
        row = self._packed[key].gather((0,))[0]
        # Match the current Mini row reader's materialization, including its
        # normalization before the common cosine similarity and weighted mean.
        return F.normalize(torch.tensor(row, dtype=torch.float32, device="cpu").reshape(1, -1), dim=-1)[0]


class _WorkerRecall:
    """Only the fields read by the resident (not SQLite) VSA algorithm."""
    space, assemblies, neuron_vectors = HypervectorSpace, (), None

    def __init__(self, leaf, policy, stopped):
        self.leaf, self.policy, self.stopped = leaf, policy, stopped
        self.assembly_vectors = _PackedAssemblyRows(leaf.packed, stopped)
        self.assembly_by_id = leaf.assembly_by_id
        self.thread, self.frame = get_ident(), current_generation_invocation()
        self.live = True

    def _effective_recall_graph(self): return self.leaf.graph

    def __call__(self, cue):
        leaf = self.leaf
        if (not self.live or self.thread != get_ident() or self.frame is None
                or current_generation_invocation() is not self.frame or not PRIVATE_OPERATION.get()
                or not acceleration_enabled() or torch.is_grad_enabled()):
            raise RuntimeError("Mini prepared recall lost its original private forward")
        _check_cancelled(self.stopped)
        with self.policy.reserve_ram(leaf.scratch, "Mini private regional recall scratch", _optional_coalesced=True):
            if not _finite_vector(cue, leaf.width):
                raise ValueError("Mini prepared recall needs the original regional CPU cue")
            try:
                value, _hits = NeuralSubstrate._recall_vector_impl(self, cue, workspace_slots=leaf.slots,
                    record_activity=False, cancelled=self.stopped)
                _check_cancelled(self.stopped)
                return value
            finally:
                self.__dict__.pop("_last_recall_audit", None)
                self.__dict__.pop("_last_recall_rounds", None)


class _PreparedLeaf:
    def __init__(self, member, policy, lifetime, stopped, available):
        self.member = member
        memory = member.memory
        self.width, self.slots = memory.space.dimensions, member.config.working_memory_slots
        with _quiescent_memory(memory):
            if (memory._thread != get_ident() or memory.policy is not policy or type(memory.space) is not HypervectorSpace
                    or type(memory.assemblies) is not list or type(self.slots) is not int or self.slots < 1
                    or "similarity" in vars(memory.space)):
                raise ValueError("Mini prepared recall needs the serialized original source and workspace")
            n, a, e = len(memory.neurons), len(memory.assemblies), len(memory.synapses)
            rows = memory.neuron_vectors.rows.owners
            count = len(rows) + len(memory.synapses.rows.owners)
            self.revision = self._revision()
            amount = 65536 + 1024 * (n + a + e + count)
            if amount > available or self.width < 1:
                raise ValueError("Mini prepared recall exceeds its optional memory envelope")
            indexed = memory._assembly_indexed_count
            reuse = memory._assembly_index_source is memory.assemblies and 0 <= indexed <= a
            references = sum(len(row["neuron_ids"]) for row in memory.assemblies)
            if reuse:
                references += sum(len(row["neuron_ids"]) for row in memory._assembly_by_id.values())
            amount += 32 * references + sum(owner._inference_snapshot_sizes()[0] for owner in rows.values())
            if amount > available:
                raise ValueError("Mini prepared recall exceeds its optional memory envelope")
            self.bytes = amount
            lease = lifetime.enter_context(policy.reserve_ram(amount, "Mini prepared regional recall source", _optional_coalesced=True))
            _check_cancelled(stopped)
            if self._revision() != self.revision or rows is not memory.neuron_vectors.rows.owners:
                raise RuntimeError("Mini recall source changed during its RAM admission")
            with memory.pager._lock:
                owners = mini_substrate_owners(memory)
                if any(owner._active_update is not None or owner._poisoned or owner._publication is None for _, owner in owners):
                    raise ValueError("Mini prepared recall cannot borrow a tentative factor publication")
                self.owners = tuple((name, owner, owner._publication) for name, owner in owners)
            packed, source = {}, []
            for identifier in memory.assembly_vectors:
                _check_cancelled(stopped)
                owner = rows[memory.neuron_vectors._ids[identifier]]
                with owner.inference(pager=memory.pager) as snapshot:
                    packed[identifier] = snapshot.projection
                    source.append((owner, owner._publication, snapshot))
            self.packed, self.source = MappingProxyType(packed), tuple(source)
            # The stock append-aware index is derived. Use its already
            # selected prefix and compute any tail privately (last ID wins).
            by_id = dict(memory._assembly_by_id) if reuse else {}
            for index in range(indexed if reuse else 0, a):
                record = memory.assemblies[index]
                identifier = str(record.get("id", ""))
                if identifier:
                    by_id[identifier] = record
            self.assembly_by_id = MappingProxyType({key: MappingProxyType({"neuron_ids": tuple(by_id[key]["neuron_ids"])})
                for key in packed if key in by_id})
            adjacency, incoming, eligible, inhibitory = memory._effective_recall_graph()
            self.graph = (MappingProxyType({key: tuple(edges) for key, edges in adjacency.items()}),
                MappingProxyType(dict(incoming)), eligible, inhibitory)
            self.scratch = 65536 + 32 * references + 1024 * (n + a + len(packed) + e) + 128 * self.width
            self.validate()
            lease.mark_allocated(amount)

    def _revision(self):
        member = self.member
        memory = member.memory
        return (memory.state_revision, memory.neurons.graph_revision, memory.space.dimensions,
            member.config.working_memory_slots, len(memory.neurons), len(memory.assemblies), len(memory.synapses),
            len(memory.assembly_vectors))

    def validate(self):
        memory = self.member.memory
        with _quiescent_memory(memory):
            with memory.pager._lock:
                current = tuple((name, owner, owner._publication) for name, owner in mini_substrate_owners(memory))
                if (self._revision() != self.revision or len(current) != len(self.owners)
                        or any(name != old_name or owner is not old or publication is not old_publication
                            or owner._active_update is not None or owner._poisoned
                            for (name, owner, publication), (old_name, old, old_publication) in zip(current, self.owners, strict=True))):
                    raise RuntimeError("Mini prepared recall changed its original learned source")
            for owner, publication, snapshot in self.source:
                with owner._scope(memory.pager) as pin:
                    owner._require_inference_snapshot(dict(pin.buffers), publication, snapshot)
            for owner in memory.synapses.rows.owners.values():
                with owner._scope(memory.pager) as pin:
                    raw = _bytes_view(dict(pin.buffers)[_WEIGHTS])
                    if _digest(raw) != owner._publication.digests[tuple(owner._sizes).index(_WEIGHTS)]:
                        raise RuntimeError("Mini prepared recall changed an original packed contact page")


class PreparedMiniRecallWave:
    def __init__(self, decoder, policy, *, cancelled):
        from .mini_connected_decoder import MiniConnectedDecoder

        memory = getattr(decoder, "mini_memory", None)
        if (not acceleration_enabled() or type(decoder) is not MiniConnectedDecoder or decoder.training
                or type(memory) is not MiniConnectedMemory or memory._decoder() is not decoder
                or type(policy) is not ResourcePolicy or memory._policy is not policy
                or policy.execution_device not in (None, "cpu", "cpu:0") or not callable(cancelled)
                or PRIVATE_OPERATION.get() or current_generation_invocation() is not None):
            raise ValueError("Mini recall preparation needs the original CPU wave owner")
        memory._require()
        self.memory, self.policy, self.cancelled, self.thread = memory, policy, cancelled, get_ident()
        self._lock, self._workers, self.closed = Lock(), 0, False
        with ExitStack() as lifetime, torch.no_grad():
            self.projections = lifetime.enter_context(best_work_mini_projection_sources(decoder, policy, cancelled))
            if self.projections is None:
                raise ValueError("Mini wave needs its admitted immutable decoder projection sources")
            available, leaves = 8 * MIB, []
            for member in memory._members:
                _check_cancelled(cancelled)
                leaf = _PreparedLeaf(member, policy, lifetime, cancelled, available)
                available -= leaf.bytes
                leaves.append(leaf)
            self.leaves = tuple(leaves)
            self.validate()
            self._lifetime = lifetime.pop_all()

    def validate(self):
        if self.closed or self.thread != get_ident() or self._workers:
            raise RuntimeError("Mini recall can only settle on its owner after joining all readers")
        _check_cancelled(self.cancelled)
        self.memory._require()
        self.projections.validate()
        for leaf in self.leaves:
            _check_cancelled(self.cancelled)
            leaf.validate()

    @contextmanager
    def worker(self, stopped):
        with self._lock:
            if self.closed or get_ident() == self.thread or not acceleration_enabled() or not PRIVATE_OPERATION.get():
                raise RuntimeError("Mini prepared recall requires its admitted private worker")
            self._workers += 1
        readers = {}
        try:
            for leaf in self.leaves:
                _check_cancelled(stopped)
                readers[id(leaf.member.region)] = _WorkerRecall(leaf, self.policy, stopped)
            with self.projections.worker(stopped):
                yield readers
        finally:
            for reader in readers.values():
                reader.live = False
                reader.assembly_vectors = reader.assembly_by_id = reader.leaf = None
            readers.clear()
            with self._lock:
                self._workers -= 1

    def close(self):
        with self._lock:
            if self.thread != get_ident() or self._workers:
                raise RuntimeError("Mini prepared recall cannot retire before its workers join")
            self.closed = True
        for leaf in self.leaves:
            leaf.source = leaf.packed = leaf.assembly_by_id = leaf.graph = None
        self.leaves = ()
        self._lifetime.close()
