"""Owner-frozen derived recall graph, worker-private read sessions/activity.

The graph's learned source and every connected exchange remain authoritative.
Only existing disposable execution indexes are borrowed read-only; no source
weights, neuron corpus or whole model are cloned into branch memory.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar


_BINDINGS = ContextVar("omni_connected_recall_wave", default=None)


def current_connected_recall(region, ordinary):
    bindings = _BINDINGS.get()
    if bindings is None: return ordinary
    if id(region) not in bindings:
        raise RuntimeError("connected forward reached an unowned regional recall")
    return bindings[id(region)]


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class FrozenRecallGraph:
    """Non-owning exact index descriptor; SQLite attaches it read-only."""
    def __init__(self, graph, synapses, neurons):
        self.graph, self.synapses, self.neurons = graph, synapses, neurons
        self.path = graph.path
        self.identity = _stamp(self.path)
        self.revisions = (synapses.graph_revision, neurons.graph_revision)
        self.eligible_edges, self.inhibitory_edges = graph.eligible_edges, graph.inhibitory_edges
        self.refresh(synapses, neurons)
    def refresh(self, synapses, neurons):
        graph = self.graph
        if (synapses is not self.synapses or neurons is not self.neurons
                or graph.closed or graph.invalid or _stamp(self.path) != self.identity
                or (synapses.graph_revision, neurons.graph_revision) != self.revisions
                or (graph.applied_synapse_revision, graph.applied_neuron_revision) != self.revisions
                or (graph.queued_synapse_revision, graph.queued_neuron_revision) != self.revisions):
            raise RuntimeError("connected read-only recall graph changed during its owned wave")
        return True
    def close(self):
        # The serialized brain, never an individual worker, owns this index.
        pass


class PreparedConnectedRecallWave:
    def __init__(self, decoder, policy, *, cancelled):
        from .connected_regions import NativeRegion
        from .connected_recall_binding import ConnectedRecallBinding, recall_source_snapshot
        from .connected_transaction import _ACTIVE
        if _ACTIVE.get() is not None:
            raise RuntimeError("concurrent recall cannot borrow a live learning transaction")
        self.rows, self.policy, self.cancelled, self.closed = [], policy, cancelled, False
        self.decoder = decoder
        self._mini = None
        self._ultra = None
        if vars(decoder).get("mini_memory") is not None:
            from .mini_connected_recall_wave import PreparedMiniRecallWave

            self._mini = PreparedMiniRecallWave(decoder, policy, cancelled=cancelled)
            return
        from .connected_regions import ConnectedOmniDecoder
        from .ultra_native_cortical_runtime import has_cortical_runtime
        if type(decoder) is ConnectedOmniDecoder and has_cortical_runtime(decoder):
            from .ultra_best_work_recall import PreparedUltraRecallWave

            self._ultra = PreparedUltraRecallWave(decoder, policy, cancelled=cancelled)
            return
        self.regions = tuple(region for region in decoder.modules() if isinstance(region, NativeRegion))
        for region in self.regions:
            binding = region._recall
            if binding is None:
                self.rows.append((region, None, None, None))
                continue
            if type(binding) is not ConnectedRecallBinding:
                raise ValueError("concurrent connected recall needs its declared native binding")
            reserve = lambda size: policy.reserve_ram(size, "connected recall wave source identity")
            snapshot = recall_source_snapshot(binding, reserve=reserve, check_cancelled=self.check)
            source = binding.authoritative_source
            graph = source._prepare_paged_recall_graph(cancelled=cancelled)
            frozen = FrozenRecallGraph(graph, source.synapses, source.neurons)
            if recall_source_snapshot(binding, reserve=reserve, check_cancelled=self.check) != snapshot:
                raise RuntimeError("connected recall source changed during wave preparation")
            self.rows.append((region, binding, frozen, snapshot))
        self.validate()

    def check(self):
        if self.closed: raise RuntimeError("connected recall wave owner is closed")
        if self.cancelled(): raise InterruptedError("connected recall wave stopped")

    def validate(self):
        from .connected_regions import NativeRegion
        from .connected_recall_binding import recall_source_snapshot
        self.check()
        if self._mini is not None:
            return self._mini.validate()
        if self._ultra is not None:
            return self._ultra.validate()
        if tuple(region for region in self.decoder.modules() if isinstance(region, NativeRegion)) != self.regions:
            raise RuntimeError("connected recall topology changed before delivery")
        for region, binding, graph, snapshot in self.rows:
            if region._recall is not binding:
                raise RuntimeError("connected recall binding changed during its wave")
            if binding is None: continue
            if recall_source_snapshot(binding,
                reserve=lambda size: self.policy.reserve_ram(size, "connected recall wave source identity"),
                check_cancelled=self.check) != snapshot:
                raise RuntimeError("connected recall learned source changed during its wave")
            graph.refresh(binding.authoritative_source.synapses, binding.authoritative_source.neurons)

    @contextmanager
    def worker(self, stopped):
        from .connected_transaction import _ACTIVE
        from .paged_read_session import _READ
        if _ACTIVE.get() is not None:
            raise RuntimeError("worker cannot inherit a live connected learning transaction")
        # A copied ContextVar must not carry the owner's SQLite connection
        # across threads. Each recall creates/closes its own admitted keepers.
        read_token = _READ.set(None)
        token, owners, bindings = None, [], {}
        try:
            if self._mini is not None:
                with self._mini.worker(stopped) as mini_bindings:
                    token = _BINDINGS.set(mini_bindings)
                    yield
                return
            if self._ultra is not None:
                with self._ultra.worker(stopped) as ultra_bindings:
                    token = _BINDINGS.set(ultra_bindings)
                    yield
                return
            for region, binding, graph, _snapshot in self.rows:
                if stopped(): raise InterruptedError("connected worker stopped before recall ownership")
                if binding is None:
                    bindings[id(region)] = None
                    continue
                view, private, lease = binding.private(cancelled=stopped,
                    transfer=lambda value, target: value.detach().to(device=target),
                    reserve_metadata=lambda size: self.policy.reserve_ram(size, "private connected wave membership"))
                owners.append((view, lease))
                view._paged_recall_graph = ((id(view.synapses), id(view.neurons)), graph)
                bindings[id(region)] = private
            token = _BINDINGS.set(bindings)
            yield
        finally:
            if token is not None: _BINDINGS.reset(token)
            try:
                failure = None
                for view, lease in reversed(owners):
                    try: view.release_paged_recall_scratch()
                    except BaseException as error: failure = failure or error
                    finally:
                        try: lease.release()
                        except BaseException as error: failure = failure or error
                if failure is not None: raise failure
            finally:
                _READ.reset(read_token)

    def close(self):
        # The dispatcher's held wave reservation owns this bounded metadata;
        # the source graph itself remains owned by its native memory object.
        if self._mini is not None:
            self._mini.close()
            self._mini = None
        if self._ultra is not None:
            self._ultra.close()
            self._ultra = None
        self.closed = True
        self.rows.clear()
        self.regions = ()
