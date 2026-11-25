"""Same-brain Basic preview and operational, nonlearning router activity.

Preview borrows the existing LIF population with ONLY its two activity buffer
values temporarily rebound to admitted copies. Operational learn=False routing
uses the actual buffers. Both call the same shared route/LIF math and actual
packed projections: no new model, canonical update, RNG draw or learning Step.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import math
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import basic_tables as T
from .basic_activity import activity_binding
from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _BasicOutputStorage, _safe_bytes


_KEY = object()
_SCOPE = ContextVar("omni_actual_basic_preview_scope", default=None)
_ACTOR = ContextVar("omni_actual_basic_read_activity_actor", default=None)
_SCOPES, _ACTORS, _OUTPUTS = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()
_SCOPE_ORIGINS, _ACTOR_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_LIVE_ACTORS = weakref.WeakKeyDictionary()
_CUSTODY = set()
_POPULATION = ("population.membrane", "population.spike_count")


def _brain_domain(brain):
    from .basic_learning import basic_domain_for_brain
    return basic_domain_for_brain(brain)


def _digest(owner, value):
    return owner._activity_digest(value) if value.dtype == torch.float32 and value.ndim else owner._digest(value)


def _recurrent_signature(domain):
    from .basic_native_factory import _CFC_ACTIVITY_ORIGINS, _LTC_ACTIVITY_ORIGINS
    from .basic_liquid import _SAVED as cfc
    from .basic_ltc import _SAVED as ltc
    result = []
    for maps, saved in ((_CFC_ACTIVITY_ORIGINS, cfc), (_LTC_ACTIVITY_ORIGINS, ltc)):
        values = maps.get(domain)
        if values is None: raise BasicSourceIntegrityError("Basic preview lost its actual recurrent activity map")
        records = []
        for name, entry in values.items():
            original = saved.get(entry)
            if original is None: raise BasicSourceIntegrityError("Basic preview encountered unissued recurrent activity")
            _declaration, value, binding, digest = original
            owner = next(iter(domain._owners.values()))
            records.append((name, id(entry), activity_binding(value), digest, _digest(owner, value)))
        result.append((id(values), tuple(records)))
    return tuple(result)


class _PreviewScope:
    def __init__(self, key, brain, domain, fresh_activity=False):
        if key is not _KEY: raise TypeError("Basic preview scopes have no public issuer")
        from .basic_native_factory import basic_brain_binding
        from .basic_router import require_basic_router_view
        from .spiking import LIFPopulation
        if basic_brain_binding(domain)[0] is not brain: raise TypeError("Basic preview belongs to another actual brain")
        if type(fresh_activity) is not bool: raise TypeError("Basic preview freshness must be explicit")
        self.brain, self.domain, self.thread = brain, domain, threading.get_ident()
        self.fresh_activity = fresh_activity
        self.origin = require_basic_router_view(brain.router)
        self.actor, self.busy, self.closed = None, False, False
        self.lif_step = LIFPopulation.step
        self.liquid = brain.liquid_state
        self.before = self.signature()
        _SCOPES.add(self); _CUSTODY.add(self)
        _SCOPE_ORIGINS[self] = brain, domain, self.thread, self.origin, self.lif_step, self.liquid, self.before, fresh_activity

    def signature(self):
        domain, owner = self.domain, self.origin.input_owner
        state = domain._rng_state()
        return (id(domain._generator), hashlib.sha256(state.numpy().tobytes()).digest(), id(domain._learning_head),
            activity_binding(self.brain.liquid_state), _digest(owner, self.brain.liquid_state), _recurrent_signature(domain),
            tuple((name, id(value), _digest(owner, value)) for name, value in self.origin.activity.values.items()))

    def require(self):
        from .spiking import LIFPopulation
        original = _SCOPE_ORIGINS.get(self)
        if (self not in _SCOPES or original is None or self.closed or _SCOPE.get() is not self
                or self.brain is not original[0] or self.domain is not original[1] or self.thread != original[2]
                or self.origin is not original[3] or self.lif_step is not original[4] or self.liquid is not original[5]
                or self.before is not original[6] or self.fresh_activity is not original[7] or self.brain.liquid_state is not self.liquid
                or threading.get_ident() != self.thread or LIFPopulation.step is not self.lif_step):
            raise BasicSourceIntegrityError("Basic preview lost its original same-brain activity scope")
        if self.signature() != self.before:
            raise BasicSourceIntegrityError("Basic preview changed original router/recurrent activity or private RNG")
        return self

    def drop_metadata(self):
        # This scope owns no allocation grant. Its original host activity
        # references must not outlive the completed read in an exception's
        # traceback and thereby pin otherwise retired native output storage.
        self.closed = True
        self.actor = self.origin = self.liquid = self.brain = None
        _SCOPE_ORIGINS.pop(self, None); _CUSTODY.discard(self)


@contextmanager
def basic_preview_activity(brain, *, fresh_activity=False):
    if type(fresh_activity) is not bool: raise TypeError("Basic preview freshness must be explicit")
    domain = _brain_domain(brain)
    if domain is None:
        yield None
        return
    previous = _SCOPE.get()
    if previous is not None:
        previous.require()
        if previous.brain is not brain or previous.domain is not domain or previous.fresh_activity != fresh_activity:
            raise RuntimeError("Basic preview cannot borrow another actual brain")
        yield previous
        return
    scope = _PreviewScope(_KEY, brain, domain, fresh_activity)
    token = _SCOPE.set(scope)
    try:
        with torch.no_grad():
            scope.require()
            yield scope
            scope.require()
        scope.drop_metadata()
    except BaseException as error:
        try: scope.require()
        except BaseException as integrity:
            integrity.retirement_owner, integrity.operation_error = scope, error
            raise integrity from error
        scope.drop_metadata()
        raise
    finally: _SCOPE.reset(token)


class _ReadOutput(_BasicOutputStorage):
    def __init__(self, actor):
        super().__init__(actor.origin.input_owner)
        self.actor, self.policy, self.grant_field = actor, actor.domain.policy, "lease"
        T._RAM_OWNERS.add(self); _OUTPUTS.add(self)
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs:
                raise RuntimeError("Basic read activity retains its actual unknown output admission")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active:
            actor = self.actor
            if actor is not None:
                actor.retry_cleanup()
                self.actor = None


def basic_preview_output_pending(value):
    return type(value) is _ReadOutput and value in _OUTPUTS and value in T._RAM_PENDING


class _Track(TorchDispatchMode):
    def __init__(self, actor): super().__init__(); self.actor = actor
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        actor = require_basic_read_activity_actor(self.actor, self.actor.view, self.actor.idea)
        value = func(*args, **(kwargs or {}))
        def bind(result):
            if type(result) is torch.Tensor:
                if result.untyped_storage()._cdata not in actor.borrowed: actor.promise.bind(result)
            elif type(result) in (tuple, list):
                for item in result: bind(item)
        bind(value)
        return value


class _ReadActivity:
    def __init__(self, key, brain, domain, view, idea, preview, scope):
        if key is not _KEY: raise TypeError("Basic read activity has no public/JSON issuer")
        from .basic_router import require_basic_router_view
        from .spiking import LIFPopulation
        self.brain, self.domain, self.view, self.idea = brain, domain, view, idea
        self.origin = require_basic_router_view(view)
        self.declaration, self.population = self.origin.declaration, self.origin.activity.population
        self.preview, self.scope, self.thread = preview, scope, threading.get_ident()
        self.values = dict(self.origin.activity.values) if preview else self.origin.activity.values
        self.shadow_expected = {}
        self.original_values = tuple((name, value, _digest(self.origin.input_owner, value)) for name, value in self.origin.activity.values.items())
        self.before = dict((name, digest) for name, _value, digest in self.original_values)
        self.original_buffers = self.population._buffers
        self.lif_step, self.generator, self.head = LIFPopulation.step, domain._generator, domain._learning_head
        self.rng = hashlib.sha256(domain._rng_state().numpy().tobytes()).digest()
        self.binding, self.sha = activity_binding(idea), self.origin.input_owner._activity_digest(idea)
        self.busy, self.projecting, self.math_depth, self.closed, self.overlay = False, None, 0, False, False
        self.children, self.promise = [], None
        self.borrowed = {idea.untyped_storage()._cdata, *(value.untyped_storage()._cdata for _name, value, _sha in self.original_values)}
        _ACTORS.add(self); _CUSTODY.add(self)
        _ACTOR_ORIGINS[self] = (brain, domain, view, idea, self.origin, self.population, self.thread,
            self.original_buffers, self.original_values, preview, scope, self.lif_step, self.generator, self.head)
        self.promise = _ReadOutput(self)

    def require(self):
        require_basic_read_activity_actor(self, self.view, self.idea)
        from .spiking import LIFPopulation
        if (self.closed or torch.is_grad_enabled() or self.thread != threading.get_ident()
                or activity_binding(self.idea) != self.binding or self.origin.input_owner._activity_digest(self.idea) != self.sha
                or self.domain._generator is not self.generator or self.domain._learning_head is not self.head
                or hashlib.sha256(self.domain._rng_state().numpy().tobytes()).digest() != self.rng
                or LIFPopulation.step is not self.lif_step or self.population._buffers is not self.original_buffers):
            raise BasicSourceIntegrityError("Basic read route lost its original idea/LIF/private-state source")
        for name, value, original_sha in self.original_values:
            if self.origin.activity.values.get(name) is not value:
                raise BasicSourceIntegrityError("Basic read route replaced actual intrinsic activity storage")
            expected = original_sha if self.preview else self.before[name]
            if _digest(self.origin.input_owner, value) != expected:
                raise BasicSourceIntegrityError("Basic read activity changed outside its actual LIF frontier")
        for name in _POPULATION:
            expected = self.values[name] if self.overlay else dict((key, value) for key, value, _sha in self.original_values)[name]
            if self.population._buffers.get(name.split(".")[1]) is not expected:
                raise BasicSourceIntegrityError("Basic read LIF buffer is not its exact original/admitted overlay")
            if self.overlay and _digest(self.origin.input_owner, expected) != self.shadow_expected[name]:
                raise BasicSourceIntegrityError("Basic preview shadow changed outside its actual LIF frontier")
        if self.scope is not None: self.scope.require()
        self.origin.topology.require()
        return self

    def prepare(self, steps):
        self.require()
        self.busy = True
        if self.scope is not None: self.scope.busy = True
        try:
            # Copied state is only two N-vectors; the remaining conservative
            # allowance covers projected/recurrent/previous/total LIF activity
            # and bounded sparse64 tiles, not a learned N-squared matrix.
            T._reserve(self.promise, _safe_bytes(262144 + self.declaration.neurons * 4 * 128
                + self.idea.untyped_storage().nbytes()), "Basic readonly/operational LIF activity")
        finally:
            self.busy = False
            if self.scope is not None: self.scope.busy = False
        self.require()
        if self.preview:
            for name in _POPULATION:
                value = (torch.zeros_like(self.values[name]) if self.scope.fresh_activity else self.values[name].clone())
                self.promise.bind(value); self.values[name] = value
                self.shadow_expected[name] = _digest(self.origin.input_owner, value)
            # Same genuine population/method; only its already-admitted DATA
            # values change for this readonly calculation, not the module.
            self.overlay = True
            for name in _POPULATION: self.original_buffers[name.split(".")[1]] = self.values[name]
        self.require()

    @contextmanager
    def activity(self):
        self.require()
        if self.busy or self.projecting is not None or self.math_depth:
            raise RuntimeError("Basic read activity cannot nest a native Source inside its Torch tracker")
        self.math_depth = 1
        try:
            with _Track(self): yield
        finally:
            self.math_depth = 0
            if self.promise.lease is not None: self.promise.retry_cleanup()

    @contextmanager
    def _read(self, owner, values):
        self.require()
        if self.busy or self.math_depth or self.projecting is not None:
            raise RuntimeError("Basic read projection cannot replace another actual source")
        from .basic_native_factory import _OWNER_DOMAINS
        if (_OWNER_DOMAINS.get(owner) is not self.domain or owner not in
                (self.origin.input_owner, self.origin.output_owner, *(value for _key, value in self.origin.topology.ordered()))):
            raise TypeError("Basic read projection is outside its actual router")
        self.projecting = owner
        source = None
        try:
            source = owner.read_source(values)
            self.children.append(source)
            with source: yield source
            self.children.remove(source)  # Exact child close RETURN acknowledged.
        finally:
            self.projecting = None

    def project(self, owner, values):
        with self._read(owner, values) as source: return source.forward()

    def recurrent_projection(self, owner, values):
        return self.project(owner, values)

    def active_synapses(self):
        from .basic_ternary_codec import _group_rank
        from .basic_ternary_layout import group_bit_span
        self.require()
        count = 0
        for _key, owner in self.origin.topology.ordered():
            with self.activity(): zero = torch.zeros((1, owner.in_features), dtype=torch.float32)
            with self._read(owner, zero) as source:
                source.require()
                for group in range(owner.layout.weights.groups):
                    span = group_bit_span(owner.layout.weights, group)
                    rank = _group_rank(owner._read_bytes(owner._basic_codes, span.byte_start, span.byte_count), span)
                    for _index in range(span.trits): rank, digit = divmod(rank, 3); count += digit != 1
                source.require()
            zero = None
        return count

    def note_activity(self):
        require_basic_read_activity_actor(self, self.view, self.idea)
        if self.busy or self.projecting is not None:
            raise RuntimeError("Basic LIF activity cannot be acknowledged inside a quota/native callback")
        for name in _POPULATION:
            target = self.shadow_expected if self.preview else self.before
            target[name] = _digest(self.origin.input_owner, self.values[name])
        self.require()

    def finish(self, output):
        self.require(); self.promise.bind(output)
        return output

    def close(self):
        if self.closed: return
        require_basic_read_activity_actor(self, self.view, self.idea)
        if self.busy or self.math_depth or self.projecting is not None:
            raise RuntimeError("Basic read producer cannot retire inside an actual callback/source")
        if self.overlay:
            for name, value, _digest_value in self.original_values:
                if name in _POPULATION:
                    key = name.split(".")[1]
                    if self.original_buffers.get(key) is not value and self.original_buffers.get(key) is not self.values[name]:
                        raise BasicSourceIntegrityError("Basic preview refuses to replace another LIF activity buffer")
                    self.original_buffers[key] = value
            self.overlay = False
        # Cleanup-only source retirement, not a fresh read/rebaseline grant.
        # A failed read still withdraws this producer and its copied DATA;
        # actual output/native-child grants retain their existing custody.
        self.values = None; self.idea = None
        self.closed = True; self.promise.close()
        if self.scope is not None: self.scope.actor = None
        if not self.children: self._drop_metadata()

    def _drop_metadata(self):
        # Output storage/unknown RAM custody is the existing canonical
        # receiver's, not these original neuron references. Keeping them
        # alive until a visible output dies would wedge router DATA close.
        self.original_values = (); self.original_buffers = None
        self.population = self.origin = self.brain = self.scope = None
        self.before.clear(); self.shadow_expected.clear()
        _ACTOR_ORIGINS.pop(self, None); _CUSTODY.discard(self)
        if self.promise.actor is self: self.promise.actor = None

    def retry_cleanup(self):
        if not self.closed: self.close()
        while self.children:
            # These are only actual Sources retained before their original
            # close RETURN. Their own typed cleanup/pins remain authoritative.
            self.children[-1].close()
            self.children.pop()
        if self in _ACTOR_ORIGINS: self._drop_metadata()


def require_basic_read_activity_actor(actor, view, idea):
    from .basic_router import _VIEWS
    original = _ACTOR_ORIGINS.get(actor) if type(actor) is _ReadActivity else None
    if (type(actor) is not _ReadActivity or actor not in _ACTORS or original is None
            or _ACTOR.get() is not actor or _LIVE_ACTORS.get(actor.domain) is not actor
            or actor.brain is not original[0] or actor.domain is not original[1] or actor.view is not original[2]
            or view is not original[2] or actor.idea is not original[3] or idea is not original[3]
            or actor.origin is not original[4] or _VIEWS.get(view) is not original[4] or actor.population is not original[5]
            or actor.thread != original[6] or threading.get_ident() != original[6]
            or actor.original_buffers is not original[7] or actor.original_values is not original[8]
            or actor.preview is not original[9] or actor.scope is not original[10]
            or actor.lif_step is not original[11] or actor.generator is not original[12] or actor.head is not original[13]):
        raise TypeError("Basic readonly routing requires its exact privately issued actor/view/idea")
    return actor


def basic_preview_population_buffer(activity, name, tensor):
    actor = _ACTOR.get()
    if actor is None or actor.origin.activity is not activity or not actor.preview or not actor.overlay: return False
    require_basic_read_activity_actor(actor, actor.view, actor.idea)
    field = name if name.startswith("population.") else "population." + name
    return (field in _POPULATION and actor.population is activity.population
        and tensor is actor.values[field] and actor.population._buffers.get(field.split(".")[1]) is tensor)


def basic_preview_fresh_activity(domain):
    """Typed current-scope query, never a string mode or borrowed flag grant."""
    scope = _SCOPE.get()
    if scope is None: return False
    scope.require()
    if scope.domain is not domain: raise RuntimeError("Basic preview freshness crossed actual brains")
    return scope.fresh_activity


def basic_preview_projection_entry(owner):
    from .basic_native_factory import _OWNER_DOMAINS
    domain = _OWNER_DOMAINS.get(owner)
    scope, actor = _SCOPE.get(), _ACTOR.get()
    if scope is not None and scope.domain is domain:
        scope.require()
        if scope.busy: raise RuntimeError("Basic preview quota callback cannot start a canonical Source")
    if actor is not None and actor.domain is domain:
        require_basic_read_activity_actor(actor, actor.view, actor.idea)
        if actor.busy or actor.math_depth or actor.projecting is not owner:
            raise RuntimeError("Basic readonly activity cannot borrow another native Source")


def require_basic_preview_write(domain):
    scope, actor = _SCOPE.get(), _ACTOR.get()
    if scope is not None and scope.domain is domain or actor is not None and actor.domain is domain:
        raise RuntimeError("Basic readonly/operational activity grants no canonical write, save, RNG or learning")


def basic_preview_domain_cleanup_entry(domain):
    """Callback-free refusal BEFORE a domain changes phase or host fields."""
    scope, actor = _SCOPE.get(), _LIVE_ACTORS.get(domain)
    if scope is not None and scope.domain is domain:
        original = _SCOPE_ORIGINS.get(scope) if type(scope) is _PreviewScope else None
        if scope not in _SCOPES or original is None or original[1] is not domain:
            raise BasicSourceIntegrityError("Basic close encountered an unissued active preview scope")
        raise RuntimeError("Basic domain cannot close inside its actual preview scope")
    if actor is not None:
        original = _ACTOR_ORIGINS.get(actor) if type(actor) is _ReadActivity else None
        if actor not in _ACTORS or original is None or original[1] is not domain:
            raise BasicSourceIntegrityError("Basic close encountered an unissued active read actor")
        raise RuntimeError("Basic domain cannot close inside an actual readonly/operational route")


def retire_basic_preview_producers(domain):
    """Before intrinsic neuron DATA retirement; never a live read/Step grant."""
    from .basic_native_factory import require_basic_domain
    require_basic_domain(domain)
    if domain._phase != "closing" or not domain._busy:
        raise RuntimeError("Basic read metadata retires only after actual domain close preflight")
    if _LIVE_ACTORS.get(domain) is not None:
        raise RuntimeError("Basic domain cannot retire an active preview/operational route")
    for actor in tuple(_CUSTODY):
        if type(actor) is _ReadActivity and actor.domain is domain:
            actor.retry_cleanup()
    for scope in tuple(_CUSTODY):
        if type(scope) is _PreviewScope and scope.domain is domain:
            if _SCOPE.get() is scope: raise RuntimeError("Basic cannot retire its active preview metadata")
            scope.drop_metadata()


def maybe_basic_preview_route(view, idea, steps, learn, threshold_offset):
    from .basic_router import require_basic_router_view
    from .basic_native_factory import _OWNER_DOMAINS, _COMPONENT_ORIGINS, basic_brain_binding
    from .basic_learning import current_basic_learning_step
    origin = require_basic_router_view(view)
    domain = _OWNER_DOMAINS.get(origin.input_owner)
    if domain is None or _COMPONENT_ORIGINS.get(domain, (None,))[0] != "brain-v1": return NotImplemented
    scope = _SCOPE.get()
    if scope is not None:
        scope.require()
        if scope.domain is not domain: raise RuntimeError("Basic preview route crossed actual brains")
        if learn: raise RuntimeError("Basic readonly preview cannot learn")
    elif learn or current_basic_learning_step(origin.input_owner) is not None: return NotImplemented
    if (torch.is_grad_enabled() or type(steps) not in (int, float) or not math.isfinite(steps)
            or type(learn) is not bool or type(threshold_offset) not in (int, float) or not math.isfinite(threshold_offset)):
        raise ValueError("Basic read routing needs its actual no-grad finite controls")
    if type(idea) is not torch.Tensor: raise TypeError("Basic read routing needs its actual CPU idea")
    if idea.ndim == 1: idea = idea.unsqueeze(0)
    if tuple(idea.shape) != (1, origin.declaration.idea_dim): raise ValueError("Basic read route has another idea shape")
    if _ACTOR.get() is not None or _LIVE_ACTORS.get(domain) is not None:
        raise RuntimeError("Basic readonly/operational routing cannot reenter")
    brain, _plan = basic_brain_binding(domain)
    actor = _ReadActivity(_KEY, brain, domain, view, idea, scope is not None, scope)
    token = _ACTOR.set(actor); _LIVE_ACTORS[domain] = actor
    if scope is not None: scope.actor = actor
    failure = None
    try:
        actor.prepare(max(1, int(steps)))
        from .basic_router_runtime import _run_read_activity
        return _run_read_activity(actor, view, idea, max(1, int(steps)), float(threshold_offset))
    except BaseException as error:
        failure = error
        error.retirement_owner = actor
        raise
    finally:
        try:
            actor.close()
        except BaseException as cleanup:
            cleanup.retirement_owner = actor
            if failure is not None: cleanup.operation_error = failure
            raise
        finally:
            if _LIVE_ACTORS.get(domain) is actor: _LIVE_ACTORS.pop(domain)
            _ACTOR.reset(token)


__all__ = ["basic_preview_activity", "maybe_basic_preview_route", "basic_preview_projection_entry",
    "require_basic_preview_write", "basic_preview_output_pending", "require_basic_read_activity_actor",
    "basic_preview_population_buffer", "basic_preview_domain_cleanup_entry", "retire_basic_preview_producers",
    "basic_preview_fresh_activity"]
