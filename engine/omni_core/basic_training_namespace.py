"""Exact Basic private-runtime participant, never a proxy/dictionary swap.

The original module objects and their actual module/buffer dictionaries remain
the originals. ONLY declared canonical buffer VALUES and fixed runtime fields
are rebound under this issued participant. Original compressed bytes/generator
are pinned/fenced, compared, and restored; private pages use TrainingCowPager.
This is not complete-brain coverage or a genuine/root commit capability.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
from pathlib import Path
import threading
import weakref

import torch

from .basic_native_factory import (require_basic_domain, _private_domain_for_namespace,
    _GENERATORS, _OWNER_DOMAINS)
from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _tensor_binding
from .training_cow import TrainingCowPager, TrainingControlCow, TrainingNamespace, PrivateTrainingSQLite
from .working_attention_paging import WorkingAttentionPager


_KEY = object()
_ISSUED, _CUSTODY = weakref.WeakSet(), set()
_GRAPHS = weakref.WeakSet()
_BINDINGS = weakref.WeakKeyDictionary()
_PRIVATE_DOMAINS = weakref.WeakKeyDictionary()
_CFC_ACTIVITY = weakref.WeakKeyDictionary()
_LTC_ACTIVITY = weakref.WeakKeyDictionary()
_ROUTER_ACTIVITY=weakref.WeakKeyDictionary()
_TREES=weakref.WeakKeyDictionary()
_CLOSE_FINISH=weakref.WeakKeyDictionary()
_CLOSED=weakref.WeakSet()
_OUTPUT_RETIREMENTS=weakref.WeakSet()
_FIELDS = ("_pager", "_native_core_pager", "_canonical_state", "_outputs", "_phase")


def require_basic_private_namespace(value, domain):
    if (type(value) is not BasicTrainingNamespace or value not in _ISSUED or value.private_domain is not domain
            or value.phase != "active" or domain._namespace is not value or _PRIVATE_DOMAINS.get(domain) is not value):
        raise TypeError("Basic private trial has no actual issued namespace/owner")
    return value


def private_namespace_for_domain(domain):
    value = _PRIVATE_DOMAINS.get(domain)
    return None if value is None else require_basic_private_namespace(value, domain)


def require_basic_namespace_preparation(value):
    if (type(value) is not BasicTrainingNamespace or value not in _ISSUED
            or value.phase != "preparing" or value._busy
            or threading.get_ident() != value.thread
            or value.original._namespace is not value):
        raise TypeError("Basic private domain requires its actual live original namespace preparation")
    value.require_original()
    return value


def prepare_basic_namespace_tree(namespace,private):
    """Private structural wrapper, SAME real six/component root objects."""
    require_basic_namespace_preparation(namespace)
    if namespace.private_domain is not private or namespace in _TREES:
        raise TypeError("Basic private tree has another actual namespace issuer")
    root=torch.nn.Module()
    root._modules.update(namespace.original._root._modules)
    private._root=private._root_origin=root
    private._nodes=dict(root.named_modules())
    _TREES[namespace]=private,root,root._modules,private._nodes,tuple(root._modules.items())


def require_basic_namespace_tree(namespace,private):
    require_basic_namespace_preparation(namespace)
    original=_TREES.get(namespace)
    if(original is None or original[0]is not private or namespace.private_domain is not private
            or private._root is not original[1]or private._root_origin is not original[1]
            or original[1]._modules is not original[2]or private._nodes is not original[3]):
        raise BasicSourceIntegrityError("private Basic structural wrapper changed from its actual issuer")
    from .basic_substrate import basic_substrate_namespace_frame
    memory=basic_substrate_namespace_frame(namespace)
    for name,module in original[4]:
        expected=memory.private_root if name=="memory"and memory is not None else module
        if original[2].get(name)is not expected:raise BasicSourceIntegrityError("Basic private tree replaced an original neural/control root")
    if tuple(original[2])!=tuple(name for name,_module in original[4]):
        raise BasicSourceIntegrityError("Basic private tree acquired an unissued structural root")
    return private


def require_basic_namespace_retirement(namespace,*,restored=False):
    """Same actual close continuation, never an active/private write grant."""
    origin=_BINDINGS.get(namespace)if type(namespace)is BasicTrainingNamespace else None
    if(namespace not in _ISSUED or origin is None or namespace.original is not origin[0]
            or namespace.policy is not origin[1]or threading.get_ident()!=origin[2]
            or namespace.brain is not origin[4]or namespace.phase!="closing"or not namespace._busy
            or namespace.original._namespace is not namespace):
        raise TypeError("Basic namespace retirement requires its exact issued original host close")
    private=namespace.private_domain
    if private is not None and(private._learning_step is not None or private._batch_snapshot is not None):
        raise BasicOwnerCleanupPending(namespace,RuntimeError("Basic namespace still owns an actual private neural fate"))
    if restored:
        if not namespace._restored:raise RuntimeError("Basic original namespace field bindings are not restored")
        for name,owner,fields,buffers,_seal in namespace._records:
            if(_OWNER_DOMAINS.get(owner)is not namespace.original or namespace.original._owners.get(name)is not owner
                    or any(owner._buffers.get(key)is not value for key,value in buffers)
                    or any(getattr(owner,key)is not value for key,value in fields if key!="_phase")):
                raise BasicSourceIntegrityError("Basic namespace cleanup lost an actual original owner/field restoration")
    return namespace


def _field_identity(values):
    digest = hashlib.sha256()
    for name, value in values.items():
        if type(name) is not str: raise TypeError("Basic graph fields require actual declared string names")
        raw = name.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "little")); digest.update(raw)
        digest.update(id(value).to_bytes(16, "little"))
    return digest.digest()


class _BasicGraphScope:
    """Retryable custody for the existing SQL and recall participants only."""
    def __init__(self, key, namespace, operations, closure, directory, flags):
        if key is not _KEY: raise TypeError("Basic graph participant has no public issuer")
        from .training_whole_operation import NativeTrainingWaveOps
        if type(operations) is not NativeTrainingWaveOps or operations.brain is not namespace.brain:
            raise TypeError("Basic graph trial requires its actual original whole-operation owner")
        self.namespace, self.operations, self.closure = namespace, operations, closure
        self.directory, self.flags = Path(directory), flags
        self.database, self.lease, self.fields, self.recalls = None, None, [], []
        self.views, self.leases, self.closed, self.busy = [], [], False, False
        _GRAPHS.add(self)

    def _require_fields(self):
        for store, original, _before, current in self.fields:
            if store.__dict__ is not original or set(original) != set(current) or any(original[name] is not value for name, value in current.items()):
                raise BasicSourceIntegrityError("Basic private graph changed its exact field/value participant binding")
        for region, original, current in self.recalls:
            if region._recall is not current:
                raise BasicSourceIntegrityError("Basic private graph replaced an original recall participant")

    def prepare(self):
        namespace = self.namespace
        require_basic_private_namespace(namespace, namespace.private_domain)
        paths, stores = self.operations._graph_paths(self.closure)
        # Borrow dictionaries and hash framing before quota; do not derive a
        # fresh baseline from values changed by the admission callback.
        origins = tuple((store, store.__dict__, _field_identity(store.__dict__)) for store in stores)
        amount = 65536 + sum(2048 + sum(128 + len(name) * 4 for name in values) for _store, values, _digest in origins)
        self.busy = namespace._busy = True
        try: self.lease = namespace.policy.reserve_ram(amount, "Basic original private graph participant framing")
        finally: self.busy = namespace._busy = False
        namespace.require_original()
        for store, values, digest in origins:
            if store.__dict__ is not values or _field_identity(values) != digest:
                raise BasicSourceIntegrityError("Basic graph source fields changed during original admission")
            self.fields.append((store, values, tuple(values.items()), dict(values)))
        self.database = PrivateTrainingSQLite(paths, self.directory / "graph", namespace.policy, self.flags.is_set, read_only=True)
        for _store, values, before, current in self.fields:
            for name, value in before:
                self._require_fields(); namespace.require_original()
                self.busy = namespace._busy = True
                try:
                    after = (None if name in {"_recall_graph_observer", "_native_transmission_observer"}
                        else namespace.controls.value(value))
                finally: self.busy = namespace._busy = False
                self._require_fields(); namespace.require_original()
                values[name], current[name] = after, after
        for _key, region, binding in self.closure["bindings"]:
            if region._recall is not binding:
                raise BasicSourceIntegrityError("Basic graph closure no longer names its actual original recall binding")
            self.busy = namespace._busy = True
            def reserve(size):
                lease = namespace.policy.reserve_ram(size, "Basic private graph activity metadata")
                self.leases.append(lease)  # Retain before the callee can lose its return ACK.
                return lease
            try:
                view, private, lease = binding.private(cancelled=self.flags.is_set, transfer=self.operations.move, reserve_metadata=reserve)
            finally: self.busy = namespace._busy = False
            self.views.append(view)
            if lease not in self.leases: raise RuntimeError("Basic recall returned a foreign unissued metadata promise")
            self._require_fields(); namespace.require_original()
            if region._recall is not binding:
                raise BasicSourceIntegrityError("Basic original recall changed during private copy")
            self.recalls.append((region, binding, private))
            region._recall = private

    def close(self):
        if self.closed: return
        if self not in _GRAPHS or self.busy or threading.get_ident() != self.namespace.thread:
            raise RuntimeError("Basic graph retirement requires its original idle same-thread participant")
        self._require_fields()
        self.namespace.require_original()
        # Restore explicit values BEFORE closing their exact private backing;
        # retain each record until the actual cleanup ACK has settled.
        for index in range(len(self.recalls) - 1, -1, -1):
            region, original, current = self.recalls[index]
            if region._recall is not current and region._recall is not original:
                raise BasicSourceIntegrityError("Basic recall cleanup refuses a foreign replacement")
            region._recall = original
            self.recalls[index] = region, original, original
        for store, values, before, current in reversed(self.fields):
            for name, original in before:
                values[name], current[name] = original, original
        self.busy = True
        try:
            for view in reversed(self.views): view.release_paged_recall_scratch()
            if self.database is not None: self.database.close(); self.database = None
            for lease in reversed(self.leases): lease.release()
            self.leases.clear(); self.views.clear()
            if self.lease is not None: self.lease.release(); self.lease = None
        finally: self.busy = False
        self._require_fields(); self.namespace.require_original()
        self.fields.clear(); self.recalls.clear()
        self.closed = True


class BasicTrainingNamespace:
    def __init__(self, key, domain, directory, cancelled, brain=None):
        if key is not _KEY: raise TypeError("Basic private namespace requires its real source issuer")
        self.original, self.policy, self.directory = domain, domain.policy, Path(directory)
        self.cancelled, self.thread, self.phase = cancelled, threading.get_ident(), "preparing"
        self.private_domain, self.pager, self.working = None, None, None
        self._lease, self._pins, self._fence, self._records, self._busy = None, [], None, [], False
        self._rng, self._source_head = None, domain._learning_head
        self._graph, self._restored, self._private_retired = None, False, False
        self._execution_counters = None
        self._module_controls = []
        self.brain, self._brain_fields, self.controls = brain, [], None
        _ISSUED.add(self); _CUSTODY.add(self)
        _BINDINGS[self] = (domain, domain.policy, self.thread, self.directory, brain,
            tuple((name, owner, owner.layout, owner._claim_lock, owner._buffers, owner._modules, owner._parameters)
                for name, owner in domain._owners.items()))

    @classmethod
    def prepare(cls, domain, directory, *, cancelled, brain=None):
        require_basic_domain(domain).require_ready()
        if not callable(cancelled): raise TypeError("Basic private cancellation must be the actual caller control")
        if domain._namespace is not None or domain._batch_snapshot is not None or domain._learning_step is not None:
            raise RuntimeError("Basic private namespace cannot replace a live learning/fate owner")
        if brain is not None:
            from .basic_learning import basic_domain_for_brain
            if basic_domain_for_brain(brain) is not domain:
                raise RuntimeError("Basic private Brain namespace has another exact original domain")
            domain.require_brain_coverage()
        value = cls(_KEY, domain, directory, cancelled, brain)
        domain._namespace, domain._phase = value, "namespace-preparation"
        try:
            value._prepare()
            return value
        except BaseException as error:
            value.phase = "failed"
            error.retirement_owner = value
            raise

    def _prepare(self):
        domain = self.original
        with domain.pager._lock, ExitStack() as locks:
            for _name, owner in domain._inventory(): locks.enter_context(owner._claim_lock)
            for name, owner in domain._inventory():
                if owner._phase != "idle" or owner._active_source is not None or owner._active_update is not None or owner._closing_call:
                    raise RuntimeError("Basic private namespace requires exact idle original module owners")
                original = tuple(owner._canonical())
                self._records.append((name, owner, tuple((field, getattr(owner, field)) for field in _FIELDS),
                    original, tuple((key, _tensor_binding(tensor), owner._digest(tensor)) for key, tensor in original)))
                owner._basic_namespace_owner, owner._phase = self, "basic-private-namespace"
                self._pins.append(domain.pager.pin_cpu_source(owner, expected_name=name, expected_policy=self.policy))
        self._rng = domain._rng_state()
        from .basic_liquid import cfc_activity_records
        _CFC_ACTIVITY[self]=cfc_activity_records(domain)
        from .basic_ltc import ltc_activity_records
        _LTC_ACTIVITY[self] = ltc_activity_records(domain)
        from .basic_router import router_activity_records
        _ROUTER_ACTIVITY[self]=router_activity_records(domain)
        from .basic_native_factory import _COMPONENT_ORIGINS
        control_originals=()
        if _COMPONENT_ORIGINS.get(domain,(None,))[0]=="brain-v1":
            from .basic_brain_factory import basic_brain_control_namespace_originals
            control_originals=basic_brain_control_namespace_originals(self)
            from .basic_brain_growth import basic_brain_growth_namespace_originals
            control_originals+=basic_brain_growth_namespace_originals(self)
            if domain._connected_rng_bank is not None:
                from .basic_connected_activity import prepare_basic_connected_activity_namespace
                control_originals+=prepare_basic_connected_activity_namespace(self)
        self._fence = _Fence(tuple(tensor for _name, _owner, _fields, buffers, _seal in self._records for _key, tensor in buffers)
            + (self._rng,) + tuple(record[2]for record in _CFC_ACTIVITY[self])
            + tuple(record[2] for record in _LTC_ACTIVITY[self])
            + tuple(value for _view,_origin,records in _ROUTER_ACTIVITY[self]for _name,value,_binding,_digest in records)
            +control_originals)
        self._fence.enter()
        self._busy = True
        try:
            bank_bytes=0 if domain._connected_rng_bank is None else 4*self._rng.numel()
            self._lease = self.policy.reserve_ram(1048576 + len(self._records) * 16384+bank_bytes,
                "Basic actual private namespace runtime/source metadata")
        finally: self._busy = False
        self.require_original()
        sources = {owner: {"buffers": dict(buffers), "name": name} for name, owner, _fields, buffers, _seal in self._records}
        self.pager = TrainingCowPager(sources, self.directory / "packed", self.policy, self.cancelled,
            cpu_hot_bytes=domain.pager.cpu_hot_bytes, accelerator_hot_bytes=0)
        self.controls = TrainingControlCow(self.pager, self.policy, self.cancelled)
        for module in domain._nodes.values():
            self._module_controls.append((module, tuple((name, name in module.__dict__, module.__dict__.get(name))
                for name in ("training", "_native_compute_device", "working_attention_pager"))))
        for _name, owner, fields, _buffers, seals in self._records:
            self.require_original()
            self.pager.materialize(owner)
            self.require_original()
            expected = tuple((key, digest) for key, _binding, digest in seals)
            if owner._digests() != expected:
                raise BasicSourceIntegrityError("Basic private target differs from its actual original pre-callback packed bytes")
            # Explicit field binding only; neither dictionary identity changes.
            owner._pager, owner._native_core_pager = self.pager, self.pager
            owner._canonical_state = (dict(fields)["_canonical_state"][0], expected)
            # No callback may start a child Source while later namespace
            # participants still own preparation fences. Actual activation
            # below publishes idle only after every explicit field is bound.
            owner._outputs, owner._phase = [], "basic-private-namespace"
        original_working = domain._working_pager
        if original_working is None:
            raise RuntimeError("Basic private learner has no actual original activity pager")
        self.working = WorkingAttentionPager(self.directory / "activity",
            resident_budget_bytes=original_working.resident_budget_bytes,
            scratch_budget_bytes=original_working.scratch_budget_bytes,
            device_tile_budget_bytes=original_working.device_tile_budget_bytes,
            resource_policy=self.policy, page_tokens=original_working.page_tokens, compute_device="cpu")
        private = _private_domain_for_namespace(self, self.pager, self.working)
        if self.brain is not None:
            # Exact explicit field participants, not a copied/proxy Brain or
            # wholesale __dict__ replacement. Full factory must seal this
            # runtime inventory before require_brain_coverage can succeed.
            for field in ("_basic_native_domain","memory","router_state_pager","core_pager", "working_attention_pager", "counters", "slow_anchors", "slow_importance",
                    "liquid_state", "resource_pause", "_allocator_recovery_pause", "_optimizer_offloaded", "events"):
                if field not in self.brain.__dict__:
                    raise RuntimeError("Basic full private runtime lacks a required original Brain field")
                before = self.brain.__dict__[field]
                self._brain_fields.append((field, before))
                if field=="_basic_native_domain":after=private
                elif field=="memory":
                    from .basic_substrate import basic_substrate_namespace_frame
                    frame=basic_substrate_namespace_frame(self)
                    if frame is None:raise RuntimeError("Basic private Brain has no actual plain memory COW participant")
                    after=frame.private_memory
                elif field=="router_state_pager":
                    from .basic_router_activity import basic_router_state_view
                    after=basic_router_state_view(private,self.brain.router)
                else:after = self.pager if field == "core_pager" else self.working if field == "working_attention_pager" else self.controls.value(before)
                setattr(self.brain, field, after)
        private._inventory(); private._require_rng()
        self.phase, domain._phase = "active", "namespace-active"
        _PRIVATE_DOMAINS[private] = self
        for _name,owner,_fields,_buffers,_seal in self._records:owner._phase="idle"

    def require_original(self):
        origin = _BINDINGS.get(self)
        if (self not in _ISSUED or origin is None or self.original is not origin[0] or self.policy is not origin[1]
                or self.thread != origin[2] or self.directory is not origin[3] or self.brain is not origin[4]
                or threading.get_ident() != origin[2] or self.original._namespace is not self):
            raise RuntimeError("Basic private namespace lost its exact original source participant")
        domain = self.original
        domain._require_origin()
        from .basic_native_factory import _COMPONENT_ORIGINS
        if _COMPONENT_ORIGINS.get(domain,(None,))[0]=="brain-v1":
            from .basic_brain_factory import require_basic_brain_control_namespace
            require_basic_brain_control_namespace(self)
            from .basic_brain_growth import require_basic_brain_growth_namespace
            require_basic_brain_growth_namespace(self)
            if domain._connected_rng_bank is not None:
                from .basic_connected_activity import require_basic_connected_activity_namespace
                require_basic_connected_activity_namespace(self)
        from .basic_packed_owner import _tensor_binding
        for _view,origin,records in _ROUTER_ACTIVITY.get(self,()):
            for _name,value,binding,digest in records:
                if _tensor_binding(value)!=binding or origin.input_owner._digest(value)!=digest:
                    raise BasicSourceIntegrityError("Basic private trial changed original router neuron/activity DATA")
        if self in _CFC_ACTIVITY:
            from .basic_liquid import cfc_activity_records
            actual=cfc_activity_records(domain)
            before=_CFC_ACTIVITY[self]
            if len(actual)!=len(before)or any(a[0]is not b[0]for a,b in zip(actual,before)):
                raise BasicSourceIntegrityError("Basic private trial changed original CfC activity DATA")
        if self in _LTC_ACTIVITY:
            from .basic_ltc import ltc_activity_records
            actual, before = ltc_activity_records(domain), _LTC_ACTIVITY[self]
            if len(actual) != len(before) or any(a[0] is not b[0] for a, b in zip(actual, before)):
                raise BasicSourceIntegrityError("Basic private trial changed original LTC activity DATA")
        if domain._learning_head is not self._source_head or self._rng is not None and not torch.equal(domain._rng_state(), self._rng):
            raise BasicSourceIntegrityError("Basic original learning head/private RNG changed during a private trial")
        for name, owner, layout, lock, buffers, modules, parameters in origin[5]:
            if (domain._owners.get(name) is not owner or owner.layout is not layout or owner._policy is not self.policy
                    or owner.owner_id != name or owner._claim_lock is not lock or owner._buffers is not buffers
                    or owner._modules is not modules or owner._parameters is not parameters):
                raise BasicSourceIntegrityError("Basic private participant replaced an original owner/control inventory")
        for _name, owner, _fields, buffers, seals in self._records:
            for (key, tensor), (expected_key, binding, raw) in zip(buffers, seals):
                if key != expected_key or _tensor_binding(tensor) != binding or owner._digest(tensor) != raw:
                    raise BasicSourceIntegrityError("Basic private trial changed original compressed bytes/versions")

    def require_private_write(self, owner):
        require_basic_private_namespace(self, self.private_domain)
        self.require_original()
        if self.private_domain._owners.get(owner.owner_id) is not owner or owner._pager is not self.pager:
            raise RuntimeError("Basic private write targets another original/private module")
        for _name, tensor in owner._canonical():
            if not self.pager.owns(owner, tensor): raise RuntimeError("Basic private write has no actual private packed page")

    def execution_counters(self):
        """Closed DATA captured from the actual private pager before teardown."""
        if self not in _ISSUED or threading.get_ident() != self.thread:
            raise RuntimeError("Basic counters have no exact original namespace participant")
        if self._execution_counters is not None: return dict(self._execution_counters)
        if self.pager is None: raise RuntimeError("Basic private counters lost their actual pager source")
        return self.pager.execution_counters()

    @contextmanager
    def graph_scope(self, operations, closure, directory, flags):
        """Existing SQL/recall protocols, explicit field/value participants."""
        require_basic_private_namespace(self, self.private_domain)
        if self.brain is None or operations.brain is not self.brain:
            raise RuntimeError("Basic graph trial has another actual original Brain owner")
        if self._graph is not None:
            raise RuntimeError("Basic private graph already has an original retained participant")
        graph = _BasicGraphScope(_KEY, self, operations, closure, directory, flags)
        self._graph = graph
        try:
            graph.prepare()
            with graph.database.activate(): yield graph.database
        finally:
            try:
                graph.close()
                self._graph = None
            except BaseException as error:
                raise BasicOwnerCleanupPending(self, error) from error

    def _finish_close(self):
        """Only the already-issued final cleanup tail, never private work."""
        origin=_BINDINGS.get(self)
        if(type(self)is not BasicTrainingNamespace or self not in _ISSUED or self not in _CUSTODY
                or origin is None or _CLOSE_FINISH.get(self)is not origin or self.phase!="closed"or not self._busy
                or self.original is not origin[0]or self.policy is not origin[1]or self.thread!=origin[2]
                or threading.get_ident()!=origin[2]or self.brain is not origin[4]
                or self._lease is not None or self.controls is not None or self.working is not None
                or self.pager is not None or self._pins or self._fence is not None or not self._restored):
            raise TypeError("Basic namespace final ACK lost its actual original closed-tail custody")
        from .basic_native_factory import _COMPONENT_ORIGINS
        if _COMPONENT_ORIGINS.get(self.original,(None,))[0]=="brain-v1":
            from .basic_brain_factory import finish_basic_brain_control_namespace
            finish_basic_brain_control_namespace(self)
            from .basic_brain_growth import finish_basic_brain_growth_namespace
            finish_basic_brain_growth_namespace(self)
        # Fallible metadata retirement is over. Until this point the original
        # owners/namespace remain unavailable to a real quota callback.
        for _name, owner, fields, _buffers, _seal in self._records:
            with owner._claim_lock:
                expected=dict(fields)["_phase"]
                if owner._phase not in("basic-private-retirement",expected):
                    raise BasicSourceIntegrityError("Basic final namespace ACK refuses a foreign original owner phase")
                claim=owner.__dict__.get("_basic_namespace_owner")
                if claim is not None and claim is not self:
                    raise BasicSourceIntegrityError("Basic final namespace ACK refuses another namespace claim")
                owner._phase=expected
                if claim is self:owner.__dict__.pop("_basic_namespace_owner")
        self._records.clear();self._brain_fields.clear();self._module_controls.clear()
        self._rng=None
        if self.original._namespace is not None and self.original._namespace is not self:
            raise BasicSourceIntegrityError("Basic final namespace ACK refuses another original namespace")
        self.original._namespace,self.original._phase=None,"ready"
        _CLOSED.add(self) # Actual final resource/field ACK BEFORE metadata unlink.
        self._drop_close_metadata()

    def _drop_close_metadata(self):
        if self not in _CLOSED:raise TypeError("Basic namespace metadata has no actual final close ACK")
        _CFC_ACTIVITY.pop(self,None);_LTC_ACTIVITY.pop(self,None)
        _ROUTER_ACTIVITY.pop(self,None);_TREES.pop(self,None)
        _OUTPUT_RETIREMENTS.discard(self)
        _BINDINGS.pop(self,None);_CLOSE_FINISH.pop(self,None)
        _CUSTODY.discard(self)

    def close(self):
        if self.phase == "closed":
            if self in _CLOSED:
                self._drop_close_metadata()
                return
            if self not in _CUSTODY:return
            if self._busy or threading.get_ident()!=self.thread:
                raise RuntimeError("Basic namespace final ACK cannot reenter another cleanup callback/thread")
            self._busy=True
            try:self._finish_close()
            except BaseException as error:raise BasicOwnerCleanupPending(self,error)from error
            finally:self._busy=False
            return
        if self._busy or self.phase=="preparing"or threading.get_ident() != self.thread:
            raise RuntimeError("Basic namespace cannot close inside admission/another thread")
        from .basic_native_factory import _COMPONENT_ORIGINS
        if _COMPONENT_ORIGINS.get(self.original,(None,))[0]=="brain-v1":
            from .basic_brain_controls import require_basic_brain_control_namespace_quiescence
            require_basic_brain_control_namespace_quiescence(self)
        self._busy = True
        try:
            private = self.private_domain
            if self._graph is not None:
                self._graph.close()
                self._graph = None
            if private is not None and self not in _OUTPUT_RETIREMENTS:
                if private._learning_step is not None or private._batch_snapshot is not None:
                    raise BasicOwnerCleanupPending(self, RuntimeError("Basic private learner/fate must settle before namespace retirement"))
                from .basic_liquid import cfc_domain_cleanup_entry,clear_cfc_activity
                cfc_domain_cleanup_entry(private)
                self.require_original()
                self.phase="closing"  # Same retryable cleanup actor BEFORE withdrawing module-held outputs.
                if self.original._connected_rng_bank is not None:
                    from .basic_connected_activity import restore_basic_connected_activity_namespace
                    from .basic_connected_memory import restore_basic_connected_memory_namespace
                    from .basic_connected_rng import restore_basic_connected_namespace_rng
                    restore_basic_connected_activity_namespace(self)
                    restore_basic_connected_memory_namespace(self)
                    restore_basic_connected_namespace_rng(self)
                    from .basic_host_phase import withdraw_basic_host_namespace_references
                    withdraw_basic_host_namespace_references(self)
                clear_cfc_activity(private)
                from .basic_ltc import ltc_domain_cleanup_entry, clear_ltc_activity
                ltc_domain_cleanup_entry(private)
                clear_ltc_activity(private)
                from .basic_brain_factory import retire_basic_brain_control_namespace
                from .basic_native_factory import _COMPONENT_ORIGINS
                if _COMPONENT_ORIGINS.get(self.original,(None,))[0]=="brain-v1":retire_basic_brain_control_namespace(self)
                if _COMPONENT_ORIGINS.get(self.original,(None,))[0]=="brain-v1":
                    from .basic_brain_growth import retire_basic_brain_growth_namespace
                    retire_basic_brain_growth_namespace(self)
                for _name, owner, _fields, _buffers, _seal in self._records:
                    owner.retry_cleanup()
                    from .basic_packed_owner import _output_pending
                    if any(promise.lease is not None or _output_pending(promise) for promise in owner._outputs):
                        raise BasicOwnerCleanupPending(self, RuntimeError("Basic private output storage is still live"))
                _OUTPUT_RETIREMENTS.add(self)  # Actual output-retirement ACK, not a saved phase flag.
            self.require_original()
            self.phase = "closing"
            if self.original._connected_rng_bank is not None:
                from .basic_connected_memory import restore_basic_connected_memory_namespace
                restore_basic_connected_memory_namespace(self)
            if private is not None:
                originals={owner for _name,owner,_fields,_buffers,_seal in self._records}
                for owner in reversed(tuple(private._owners.values())):
                    if owner not in originals:
                        owner.retry_cleanup();owner.close()
                        if _OWNER_DOMAINS.get(owner)is private:_OWNER_DOMAINS.pop(owner,None)
            if self._execution_counters is None and self.pager is not None:
                self._execution_counters = self.pager.execution_counters()
            if self.working is not None: self.working.close(); self.working = None
            if self.pager is not None and not self._private_retired:
                for _name, owner, _fields, _buffers, _seal in self._records: self.pager.retire(owner)
                self.pager.close()
                self._private_retired = True
            if not self._restored:
                from .basic_router import retire_basic_router_namespace
                retire_basic_router_namespace(self)
                for field, value in reversed(self._brain_fields): setattr(self.brain, field, value)
                for module, fields in self._module_controls:
                    for name, present, value in fields:
                        if present: module.__dict__[name] = value
                        else: module.__dict__.pop(name, None)
                for _name, owner, fields, buffers, _seal in self._records:
                    with owner._claim_lock:
                        for field, value in fields:
                            if field != "_phase": setattr(owner, field, value)
                        for key, tensor in buffers: owner._buffers[key] = tensor
                        # No fresh read/update may start in a final RCC
                        # cleanup callback before all original custody ACKs.
                        owner._phase = "basic-private-retirement"
                        _OWNER_DOMAINS[owner] = self.original
                self._restored = True
            from .basic_host_phase import(restore_basic_host_namespace,basic_host_namespace_cleanup,close_basic_host_namespace)
            restore_basic_host_namespace(self)
            with basic_host_namespace_cleanup(self):
                if self.original._connected_rng_bank is not None:
                    from .basic_connected_activity import retire_basic_connected_activity_namespace
                    from .basic_connected_plan import retire_private_basic_connected_forest
                    from .basic_connected_rng import retire_basic_connected_namespace_rng
                    retire_basic_connected_activity_namespace(self)
                    retire_private_basic_connected_forest(self)
                    retire_basic_connected_namespace_rng(self)
                from .basic_substrate import retire_basic_substrate_namespace
                retire_basic_substrate_namespace(self)
                if private is not None and private._phase != "closed":
                    _GENERATORS.pop(private, None)
                    _PRIVATE_DOMAINS.pop(private, None)
                    private._phase, private._generator = "closed", None
                    private._root, private._root_origin, private._nodes, private._owners, private._children = None, None, {}, {}, []
                self.require_original()
                if self.controls is not None: self.controls.close(); self.controls = None
                if self._lease is not None: self._lease.release(); self._lease = None
                self.require_original()
                for pin in reversed(self._pins): pin.close()
                self._pins.clear()
            if self._fence is not None: self._fence.close(); self._fence = None
            close_basic_host_namespace(self)
            self.pager=None
            _CLOSE_FINISH[self]=_BINDINGS[self]
            self.phase = "closed"
            self._finish_close()
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False

    def retry_cleanup(self): self.close()
    def __enter__(self): return self
    def __exit__(self, _kind, error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if error is not None: cleanup.operation_error = error
            raise


__all__ = ["BasicTrainingNamespace", "require_basic_private_namespace", "private_namespace_for_domain"]


def actual_training_namespace(brain, modules, directory, policy, cancelled, *, mutable_controls=None):
    from .basic_learning import basic_domain_for_brain
    domain = basic_domain_for_brain(brain)
    if domain is None:
        return TrainingNamespace(brain, modules, directory, policy, cancelled, mutable_controls=mutable_controls)
    if policy is not domain.policy or set(modules) != set(domain._nodes.values()):
        raise RuntimeError("Basic private operation does not contain its exact complete source module inventory")
    return BasicTrainingNamespace.prepare(domain, directory, cancelled=cancelled, brain=brain)
