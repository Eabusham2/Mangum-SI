"""Disposable recall frontiers over the ONE locked Ultra learned substrate.

No shallow copy, second attention membership root, learned-row clone or shared
retirement queue. Only named derived caches/frontiers are temporarily selected
while the real source is held read-only. Failure never leaves them installed.
"""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import threading

from .ultra_substrate import UltraNeuralSubstrate
from .vsa import NeuralSubstrate
from .ultra_sql_scratch import _SourceCancellation

_ACTIVE = ContextVar("ultra_private_recall_owner", default=None)
_ABSENT = object()
_RETAINED = set()


class UltraPrivateRecallCleanupError(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner, self.operation_error = owner, cause
        super().__init__("Ultra private recall retains explicit retryable cleanup ownership")


def private_recall_admission(source, amount):
    """Return None outside an actual private read; ordinary Ultra stays exact."""
    owner = _ACTIVE.get()
    if owner is None or owner.source is not source:
        return None
    return owner.admit(amount)


class UltraPrivateRecallOwner:
    def __init__(self, source, cancelled):
        if type(source) is not UltraNeuralSubstrate or not callable(cancelled):
            raise TypeError("private Ultra recall needs its exact actual substrate/cancellation owner")
        self.source, self.cancelled = source, cancelled
        self._lock, self._phase, self._closed, self._metadata = threading.RLock(), None, False, None
        self.values = dict(_paged_recall_graph=None, _last_recall_paged_state=None, _paged_idle_selector=None,
            _last_recall_audit=None, _last_recall_rounds=0, _recall_graph_cache=None,
            _weighted_representation_cache=None, _assembly_index_source=None, _assembly_indexed_count=0,
            _assembly_by_id={}, _assembly_by_fingerprint={}, _retired=deque(), _retired_vectors=deque(), _growth_leases=[])
        self._leases = []
        self._resident_bytes = 0
        with self._select("construct"):
            self._metadata = source._internal_resources.acquire(16384, "Ultra private derived recall owner")

    @contextmanager
    def _select(self, operation):
        source = self.source
        with self._lock, source._lock:
            if self._closed or self._phase is not None or source._closed or source._busy or source._admitting or source._retired or source._retired_vectors:
                raise RuntimeError("private Ultra recall requires its live quiescent source")
            self._phase, source._busy = operation, True
            saved = {name: source.__dict__.get(name, _ABSENT) for name in self.values}
            observers = [(store, store.__dict__.get("_recall_graph_observer", _ABSENT)) for store in (source.neurons, source.synapses)]
            token = _ACTIVE.set(self)
            source.__dict__.update(self.values)
            try:
                yield
            finally:
                for name in self.values: self.values[name] = source.__dict__.get(name)
                for name, value in saved.items():
                    if value is _ABSENT: source.__dict__.pop(name, None)
                    else: source.__dict__[name] = value
                for store, observer in observers:
                    if observer is _ABSENT: store.__dict__.pop("_recall_graph_observer", None)
                    else: store.__dict__["_recall_graph_observer"] = observer
                _ACTIVE.reset(token)
                source._busy, self._phase = False, None

    def admit(self, amount):
        if _ACTIVE.get() is not self or self._phase is None or not self.source._busy:
            raise RuntimeError("private recall admission has no live source capability")
        if _SourceCancellation(self.source, self.cancelled)():
            raise InterruptedError("private Ultra recall was cancelled")
        amount = max(1, int(amount))
        lease = self.source._internal_resources.acquire(amount, "Ultra private recall scratch, not learned growth")
        self._leases.append(lease)
        return True

    def recall_vector(self, cue, *, workspace_slots=None, record_activity=False, cancelled=None):
        if record_activity:
            raise ValueError("private Ultra recall cannot record learned or attention activity")
        with self._select("recall"):
            # Resident dictionaries/adjacency need a real lifetime envelope;
            # paged recall already admits its exact bounded SQL/row window.
            if self.source._paged_authority is None:
                required = 32768 + len(self.source.assembly_vectors) * 1024 + len(self.source.synapses) * 512
                if required > self._resident_bytes:
                    self.admit(required - self._resident_bytes)
                    self._resident_bytes = required
            cancel = _SourceCancellation(self.source, self.cancelled if cancelled is None else cancelled)
            # Deliberately bypass only the public activity decorator: the
            # stricter private owner already holds _lock and _busy. The same
            # actual native algorithm/mappings and Ultra paged override run.
            return NeuralSubstrate.recall_vector(self.source, cue, workspace_slots=workspace_slots,
                record_activity=False, cancelled=cancel)

    def consume(self, cue, slots):
        try: return self.recall_vector(cue, workspace_slots=slots)[0]
        finally:
            state = self.values.get("_last_recall_paged_state")
            if state is not None:
                with self._select("frontier-retirement"):
                    state.close()
                    self.source._last_recall_paged_state = None

    def __getattr__(self, name):
        # Read-only data/algorithms used by native MCP cue construction. Never
        # expose learn/edit/close methods of the borrowed learned owner.
        if name in {"space", "neuron_vectors", "extract_concepts", "vector_for_labels"}:
            return getattr(self.source, name)
        raise AttributeError(name)

    def release_paged_recall_scratch(self):
        return self.close()

    def close(self):
        if self._closed: return
        try:
            with self._select("close"):
                for field in ("_last_recall_paged_state", "_paged_idle_selector", "_paged_recall_graph"):
                    value = self.source.__dict__.get(field)
                    if value is not None:
                        (value[1] if field == "_paged_recall_graph" else value).close()
                        self.source.__dict__[field] = None
                self.source._cleanup(committed=False)
                while self._leases:
                    self._leases[-1].release(); self._leases.pop()
                if self._metadata is not None:
                    self._metadata.release(); self._metadata = None
            self._closed = True
            _RETAINED.discard(self)
        except BaseException as error:
            _RETAINED.add(self)
            raise UltraPrivateRecallCleanupError(self, error) from error


from .exact_prefix_reuse import register_native_pure_helpers as _register_wave_recall_helpers
_register_wave_recall_helpers(globals())
