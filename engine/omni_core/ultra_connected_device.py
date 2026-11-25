"""Typed device activity for one actual connected Ultra forest.

The component hosts retain their original native adapters, registry revisions
and storage leases. A connected host contributes only its real joined activity
buffers and this coordinator; all clients resolve ONE exact-policy allocator.
This is not a new allocator allowance, placement fallback or Source grant.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import inspect
import threading
import weakref

import torch

from .ultra_device_activity import UltraDeviceActivity, current_device_activity
from .ultra_native_device import UltraNativeDeviceAdapter, UltraNativeDevicePreparationError, _buffers
from .ultra_temporal import UltraTemporalPause


_ORIGINS, _PREPARED, _RESTORE_ACKS = (weakref.WeakKeyDictionary() for _ in range(3))
_FIRST_WITNESSES, _CPU_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_PLACED_IMAGES, _PLACEMENT_COUNTS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_SOURCE_SCHEMAS = weakref.WeakKeyDictionary()
_CLOSED = weakref.WeakSet()


def _components(host):
    """Actual host topology, never caller-provided adapter/member lists."""
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_native_brain_host import UltraNativeBrainHost
    singles, composites, seen = [], [], set()
    def visit(value):
        if id(value) in seen: raise ValueError("Ultra connected device lifetime aliases a constituent host")
        seen.add(id(value))
        if getattr(value, "result", None) is None or value._closed:
            raise ValueError("Ultra connected device member has no actual open forest")
        if type(value) is UltraNativeBrainHost:
            singles.append(value)
        elif type(value) is UltraConnectedBrainHost:
            composites.append(value)
            if (len(value.parent_hosts) != len(value.result.parents)
                    or any(child.result is not parent.component.result
                        for child, parent in zip(value.parent_hosts, value.result.parents))
                    or value.bridge_host.result is not value.result.bridge_result):
                raise ValueError("Ultra connected device members differ from the actual forest")
            for child in (*value.parent_hosts, value.bridge_host): visit(child)
        else: raise TypeError("Ultra device composition requires exact native Single/Composite hosts")
    visit(host)
    return tuple(singles), tuple(composites)


def _cpu_signature(records):
    """Only the retained nonlearned CPU source; bounded physical byte reads."""
    seen, result = {}, []
    for module, name, value in records:
        if type(value) is not torch.Tensor or value.device.type != "cpu" or value.layout != torch.strided:
            raise UltraTemporalPause("Ultra joined placement requires its exact canonical CPU buffers")
        storage = value.untyped_storage()
        key = storage._cdata
        if key not in seen:
            extent = storage.nbytes() // value.element_size()
            raw = value.detach().as_strided((extent,), (1,), 0).view(torch.uint8)
            digest = hashlib.sha256()
            for start in range(0, raw.numel(), 65536): digest.update(raw[start:start + 65536].numpy().tobytes())
            seen[key] = digest.digest()
        result.append((id(module), name, id(value), key, storage.nbytes(), value._version,
            tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype, value.requires_grad, seen[key]))
    return tuple(result)


def _borrowed_cpu_bytes(value):
    """Physical bytes, borrowed only: no contiguous()/tobytes()/tile copy."""
    with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
        extent = value.untyped_storage().nbytes() // value.element_size()
        raw = value.detach().as_strided((extent,), (1,), 0).view(torch.uint8)
        array = raw.numpy()
    view = memoryview(array).cast("B")
    try:
        for start in range(0, len(view), 65536): yield view[start:start + 65536]
    finally: view.release()


def _streamed_source_witness(root):
    """One digest over original field/schema/storage and borrowed CPU bytes.

    The live constructor registry metadata grant owns the traversal memo and
    constant-size view/hash descriptors. There is no second family list or
    payload allocation before the coordinator's own exact metadata admission.
    """
    digest = hashlib.sha256(b"ultra-connected-original-placement-v1")
    for module in root.modules():
        digest.update(repr((id(module), type(module).__module__, type(module).__qualname__,
            id(module._modules), id(module._buffers))).encode("utf-8"))
        for name, child in module._modules.items(): digest.update(repr((name, id(child))).encode("utf-8"))
        for name, value in module._buffers.items():
            if value is None:
                digest.update(repr((name, None)).encode("utf-8")); continue
            if type(value) is not torch.Tensor or value.layout != torch.strided:
                raise UltraTemporalPause("Ultra original placement has an undeclared buffer source")
            storage = value.untyped_storage()
            digest.update(repr((name, id(value), storage._cdata, storage.nbytes(), value._version,
                tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype,
                str(value.device), value.requires_grad)).encode("utf-8"))
            if value.device.type == "cpu":
                for chunk in _borrowed_cpu_bytes(value): digest.update(chunk)
    return digest.digest()


def _device_binding(value):
    return (id(value), value.untyped_storage()._cdata, value.untyped_storage().nbytes(), value._version,
        tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype, str(value.device), value.requires_grad)


class UltraConnectedDeviceCoordinator:
    """Issued only by the real Composite host constructor, not JSON/flags."""
    def __init__(self, host):
        from .ultra_connected_host import UltraConnectedBrainHost
        from .ultra_connected_ownership import UltraCompositeDomain
        frame = inspect.currentframe()
        try:
            caller = None if frame is None else frame.f_back
            if (type(host) is not UltraConnectedBrainHost or caller is None
                    or caller.f_code is not UltraConnectedBrainHost.__init__.__code__ or caller.f_locals.get("self") is not host
                    or host._phase != "adopt" or host._closed or type(host.result.domain) is not UltraCompositeDomain
                    or getattr(host, "_device_adapter", None) is not None
                    or getattr(host.result.domain, "_device_coordinator", None) is not None):
                raise ValueError("Ultra connected device association requires its actual unused host constructor")
        finally: del frame
        singles, composites = _components(host)
        policy = host.resources.policy
        from .optional_native_execution import ultra_native_target
        target = ultra_native_target(policy, policy.execution_device)
        if target.type == "mps": target = torch.device("mps:0")
        if any(value.resources.policy is not policy for value in (*singles, *composites)):
            raise ValueError("Ultra connected device hosts cannot combine independent RCC allowances")
        self.host, self.result = host, host.result
        self.allocator = host.resources.device_allocator()
        self.target = target
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self._lease, self._source_records, self._source_signature = None, (), ()
        self._staging, self._publication, self._all_records, self._readback = [], (), (), None
        _ORIGINS[self] = (weakref.ref(host), weakref.ref(host.result), weakref.ref(self.allocator), weakref.ref(policy),
            tuple(weakref.ref(value) for value in singles), tuple(weakref.ref(value) for value in composites),
            weakref.ref(host.result.domain), weakref.ref(host.result.domain._lease), str(target))
        # Constructor-issued metadata only. prepare() must obtain the genuine
        # constituent placement/revision receipts before any execution.
        host._device_adapter = self
        host.result.domain._device_coordinator = self

    @property
    def prepared(self): return self in _PREPARED

    @property
    def constituents(self):
        origin = _ORIGINS.get(self)
        if origin is None: raise ValueError("Ultra coordinator has no original host association")
        values = tuple(reference() for reference in origin[4])
        if any(value is None for value in values): raise RuntimeError("Ultra coordinator lost a real constituent lifetime")
        return values

    def require(self, *, prepared=True):
        origin = _ORIGINS.get(self)
        if (origin is None or self._closed or origin[0]() is not self.host or origin[1]() is not self.result
                or origin[2]() is not self.allocator or origin[3]() is not self.host.resources.policy
                or self.host.result is not self.result or self.host._closed or self.result._closed
                or self.host._device_adapter is not self or origin[6]() is not self.result.domain
                or self.result.domain._device_coordinator is not self
                or self.host.resources.device_allocator() is not self.allocator
                or self.allocator.canonical(self.allocator.native_target()) != self.allocator.canonical(origin[8])
                or str(self.target) != origin[8]):
            raise UltraTemporalPause("Ultra connected activity lost its original same-policy host/allocator association")
        singles, composites = _components(self.host)
        if (singles != tuple(reference() for reference in origin[4])
                or composites != tuple(reference() for reference in origin[5])
                or {id(value.result.registry_domain) for value in singles} != {id(value) for value in self.result.domain.domains}):
            raise UltraTemporalPause("Ultra connected device activity has another constituent registry closure")
        if prepared:
            receipt = _PREPARED.get(self)
            if receipt is None: raise UltraTemporalPause("Ultra connected device buffers have not been genuinely prepared")
            for host_ref, adapter_ref, revision in receipt[0]:
                child, adapter = host_ref(), adapter_ref()
                if (child is None or type(adapter) is not UltraNativeDeviceAdapter or child._closed
                        or child._device_adapter is not adapter or adapter.host is not child or adapter.result is not child.result
                        or not adapter.prepared or adapter._closed or adapter.allocator is not self.allocator
                        or child.resources.device_allocator() is not self.allocator
                        or child.result.registry_domain._device_adapter is not adapter
                        or adapter._prepared_registry_revision != revision
                        or child.result.registry_domain.mutation_revision != revision):
                    raise UltraTemporalPause("Ultra composite activity awaits its exact registered constituent adapter/revision")
            for host_ref, revision in receipt[1]:
                child = host_ref()
                if child is None or child.result.domain.mutation_revision != revision:
                    raise UltraTemporalPause("Ultra connected topology changed after genuine device preparation")
        return self

    def _prepared_components(self):
        singles, composites = _components(self.host)
        records = []
        for child in singles:
            adapter = getattr(child, "_device_adapter", None)
            if (type(adapter) is not UltraNativeDeviceAdapter or adapter.host is not child
                    or adapter.result is not child.result or not adapter.prepared or adapter._closed
                    or adapter._phase is not None or adapter.allocator is not self.allocator
                    or child.resources.device_allocator() is not self.allocator
                    or child.result.registry_domain._device_adapter is not adapter
                    or adapter._prepared_registry_revision != child.result.registry_domain.mutation_revision):
                raise UltraTemporalPause("Ultra connected placement needs every actual registered Single adapter/revision")
            records.append((weakref.ref(child), weakref.ref(adapter), adapter._prepared_registry_revision))
        return (tuple(records), tuple((weakref.ref(child), child.result.domain.mutation_revision) for child in composites))

    def domain_activity(self):
        with self._lock:
            self.require()
            if self._phase is not None: raise RuntimeError("Ultra connected placement/retirement is still active")
            current = current_device_activity()
            if current is not None:
                if current.allocator is not self.allocator or current.thread != threading.get_ident():
                    raise UltraTemporalPause("Ultra connected execution cannot borrow a foreign device activity owner")
                return nullcontext(current)
            return UltraDeviceActivity(self.allocator, purpose="Ultra same-policy connected native activity")

    def _require_source(self):
        if (_cpu_signature(self._source_records) != self._source_signature
                or any(module._buffers.get(name) is not value for module, name, value in self._source_records)):
            raise RuntimeError("Ultra original joined CPU activity changed during admitted placement")

    def _metadata_budget(self, canonical_source):
        from .ultra_temporal import _Lease
        from .offload import _PolicyResourceLease
        if canonical_source is None:
            lease = _ORIGINS[self][7]()
        else:
            from .ultra_connected_restore import require_canonical_connected_metadata
            lease = require_canonical_connected_metadata(canonical_source, self.host)
        policy = self.host.resources.policy
        if (type(lease) is not _Lease or lease is not self.result.domain._lease or lease.released
                or type(lease.token) is not _PolicyResourceLease or lease.token._lease.kind != "ram"
                or lease.token._lease.ledger is not policy._shared_ledger_instance):
            raise UltraTemporalPause("Ultra pre-admission witness has no actual current constructor metadata custody")
        return lease

    def _require_original_cpu(self):
        origin = _CPU_ORIGINS.get(self)
        if origin is None: raise RuntimeError("Ultra placement lost its admitted original CPU source witness")
        records = tuple((module(), name, value()) for module, name, value in origin[0])
        if any(module is None or value is None for module, _name, value in records) or _cpu_signature(records) != origin[1]:
            raise RuntimeError("Ultra original constituent CPU bytes changed across a real placement callback")
        if any(value() is None or _device_binding(value()) != binding for value, binding in origin[2]):
            raise RuntimeError("Ultra original prepared device storage binding changed during placement")

    def _capture_source_schema(self):
        """The paid original field/child namespace, before any child callback."""
        limits = _PLACEMENT_COUNTS[self]
        nodes, count = [], 0
        for module in self.result.module.modules():
            count += len(module._buffers)
            if len(nodes) >= limits[0] or count > limits[1]:
                raise RuntimeError("Ultra placed source exceeded its actual prepaid module/buffer schema")
            fields = []
            for name, value in module._buffers.items():
                if value is not None and type(value) is not torch.Tensor:
                    raise RuntimeError("Ultra placed field is not its exact original Tensor schema")
                fields.append((name, None if value is None else weakref.ref(value),
                    None if value is None else _device_binding(value)))
            nodes.append((weakref.ref(module), id(module._modules), id(module._buffers),
                tuple((name, None if child is None else weakref.ref(child)) for name, child in module._modules.items()), tuple(fields)))
        if len(nodes) != limits[0] or count != limits[1]:
            raise RuntimeError("Ultra child placement replaced its actual whole module/buffer family")
        _SOURCE_SCHEMAS[self] = tuple(nodes)  # Weak backrefs only; no value->coordinator cycle.

    def _capture_placed_image(self):
        """Only actual CPU->MPS placement may differ from the ORIGINAL schema."""
        source = _SOURCE_SCHEMAS.get(self)
        if source is None: raise RuntimeError("Ultra child RETURN has no paid original field namespace")
        nodes = []
        for reference, children_id, buffers_id, children, original_fields in source:
            module = reference()
            if (module is None or id(module._modules) != children_id or id(module._buffers) != buffers_id
                    or len(module._modules) != len(children) or len(module._buffers) != len(original_fields)
                    or tuple(module._modules) != tuple(item[0] for item in children)
                    or tuple(module._buffers) != tuple(item[0] for item in original_fields)
                    or any(child is not None and child() is None
                        or module._modules[name] is not (None if child is None else child()) for name, child in children)):
                raise RuntimeError("Ultra child callback replaced/removed/added an original field or namespace")
            fields = []
            for name, original_ref, original_binding in original_fields:
                actual = module._buffers[name]
                if original_ref is None:
                    if actual is not None: raise RuntimeError("Ultra child placement filled an undeclared original buffer")
                    fields.append((name, None, None)); continue
                original = original_ref()
                if original is None or type(actual) is not torch.Tensor:
                    raise RuntimeError("Ultra child placement lost an original registered Tensor")
                binding = _device_binding(actual)
                if actual is original:
                    if binding != original_binding: raise RuntimeError("Ultra child changed an original buffer binding in place")
                elif (original.device.type != "cpu" or actual.device != self.target or not self.allocator.owns_storage(actual)
                        or actual.dtype != original.dtype or tuple(actual.shape) != tuple(original.shape)
                        or tuple(actual.stride()) != tuple(original.stride()) or actual.storage_offset() != original.storage_offset()
                        or actual.untyped_storage().nbytes() != original.untyped_storage().nbytes()):
                    raise RuntimeError("Ultra child RETURN is not the actual original CPU buffer placement")
                fields.append((name, weakref.ref(actual), binding))
            nodes.append((reference, children_id, buffers_id, children, tuple(fields)))
        _PLACED_IMAGES[self] = tuple(nodes)

    def _require_placed_image(self):
        image = _PLACED_IMAGES.get(self)
        if image is None: raise RuntimeError("Ultra placement has no actual current field/storage witness")
        for reference, children_id, buffers_id, children, fields in image:
            module = reference()
            if (module is None or id(module._modules) != children_id or id(module._buffers) != buffers_id
                    or len(module._modules) != len(children) or len(module._buffers) != len(fields)
                    or tuple(module._modules) != tuple(item[0] for item in children)
                    or tuple(module._buffers) != tuple(item[0] for item in fields)):
                raise RuntimeError("Ultra current placed schema changed during a readback/resource callback")
            for name, child in children:
                if (child is not None and child() is None
                        or module._modules[name] is not (None if child is None else child())):
                    raise RuntimeError("Ultra readback callback replaced an actual placed module")
            for name, value_ref, binding in fields:
                actual = module._buffers[name]
                expected = None if value_ref is None else value_ref()
                if (value_ref is not None and expected is None or actual is not expected
                        or actual is not None and _device_binding(actual) != binding):
                    raise RuntimeError("Ultra readback callback rebound a current placed field/storage")

    def _verify_child_return(self):
        """Single's real RETURN is necessary, not a replacement raw witness."""
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        self._capture_placed_image()
        self._require_original_cpu()
        expected = {item[3]: item[-1] for item in _CPU_ORIGINS[self][1]}
        current = current_device_activity()
        if current is not None and current.allocator is not self.allocator:
            raise UltraTemporalPause("Ultra placement readback cannot borrow foreign device activity")
        with (nullcontext(current) if current is not None else UltraDeviceActivity(self.allocator)):
            checked, aliases, sources = set(), {}, {}
            originals = tuple((module(), name, value()) for module, name, value in _CPU_ORIGINS[self][3])
            if any(module is None or value is None for module, _name, value in originals):
                raise RuntimeError("Ultra placement lost an original returned-source field")
            for module, name, original in originals:
                self._require_placed_image()
                actual = module._buffers.get(name)
                if original.device.type != "cpu":
                    if actual is not original: raise RuntimeError("Ultra prepared constituent replaced an original device field")
                    continue
                if actual is original: continue  # This later child has not yet been placed.
                if (type(actual) is not torch.Tensor or actual.device != self.target or not self.allocator.owns_storage(actual)
                        or actual.dtype != original.dtype or tuple(actual.shape) != tuple(original.shape)
                        or tuple(actual.stride()) != tuple(original.stride()) or actual.storage_offset() != original.storage_offset()
                        or actual.untyped_storage().nbytes() != original.untyped_storage().nbytes()):
                    raise RuntimeError("Ultra child RETURN changed an original buffer/physical geometry")
                source_id, target_id = original.untyped_storage()._cdata, actual.untyped_storage()._cdata
                if target_id in aliases and aliases[target_id] != source_id:
                    raise RuntimeError("Ultra placement introduced a new mutable physical alias")
                if source_id in sources and sources[source_id] != target_id:
                    raise RuntimeError("Ultra child placements split an original mutable physical alias")
                aliases[target_id] = source_id
                sources[source_id] = target_id
                if (source_id, target_id) in checked: continue
                with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
                    raw = actual.detach().as_strided((actual.untyped_storage().nbytes() // actual.element_size(),), (1,), 0).view(torch.uint8)
                family = UltraDeviceTensorFamily(self.host.resources.hooks(), ((('placement', str(source_id)), raw),), chunk_bytes=65536)
                self._readback = family  # Actual read/pin/RCC custody BEFORE enter.
                family.__enter__()
                self._require_placed_image()
                with family.validation_window():
                    self._require_placed_image()
                    digest = hashlib.sha256()
                    for chunk in family.chunks(raw):
                        self._require_placed_image()
                        digest.update(chunk)
                    family.assert_closure(((('placement', str(source_id)), raw),))
                    self._require_placed_image()
                self._require_placed_image()
                family.__exit__(None, None, None)
                self._require_placed_image()
                self._readback = None
                if digest.digest() != expected[source_id]:
                    raise RuntimeError("Ultra actual child device bytes differ from the pre-callback CPU source")
                checked.add((source_id, target_id))
        self._require_original_cpu()
        self._require_placed_image()

    @contextmanager
    def _placement_freeze(self):
        """Real whole-forest freeze, not a placement/Source-ready flag.

        No user callback or Tensor read precedes these original execution and
        ownership fences. The short scopes never span a child Single.prepare:
        its unchanged snapshot gate and activity fences must own their LIFO.
        """
        singles, _composites = _components(self.host)
        with ExitStack() as scopes:
            for child in sorted(singles, key=lambda value: id(value.result.registry_domain)):
                # Do not invoke cancelled() until the whole source is frozen.
                scopes.enter_context(child.result.registry_domain._execution_gate.exclusive("snapshot"))
            self.result.domain._current()
            scopes.enter_context(self.result.domain._admission_fences())
            for module in self.result.module.modules():
                lock = module.__dict__.get("_ultra_native_activity_lock")
                if lock is not None:
                    scopes.enter_context(lock)
                    key = "_ultra_native_neural_state_fence"
                    if key in module.__dict__:
                        raise RuntimeError("Ultra joined source already owns an activity/checkpoint fence")
                    module.__dict__[key] = self
                    def release_marker(node=module, field=key):
                        if node.__dict__.get(field) is not self:
                            raise RuntimeError("Ultra joined placement refuses a foreign activity fence")
                        node.__dict__.pop(field)
                    scopes.callback(release_marker)
            yield

    def prepare(self, *, cancelled=None, _canonical_source=None):
        with self._lock, self.host._lock:
            self.require(prepared=False)
            if self.prepared: return self.require()
            if (self._phase is not None or self.host._phase is not None or self._lease is not None
                    or self._source_records or self._publication or self._staging or self._all_records
                    or self._readback is not None or self in _FIRST_WITNESSES):
                raise UltraNativeDevicePreparationError(self, committed=False,
                    operation_error=RuntimeError("Ultra joined placement retains its original unresolved attempt"))
            self._phase, self.host._phase = "prepare", "device-placement"
            committed = False
            try:
                children = (*self.host.parent_hosts, self.host.bridge_host)
                with self._placement_freeze():
                    budget = self._metadata_budget(_canonical_source)
                    _FIRST_WITNESSES[self] = weakref.ref(budget), _streamed_source_witness(self.result.module)
                    # Only metadata counts over the actual registry-owned
                    # module tree precede this admission, as in Single.prepare.
                    # No buffer family list, payload read or hash exists yet.
                    nodes = sum(1 for _module in self.result.module.modules())
                    buffers = sum(len(module._buffers) for module in self.result.module.modules())
                    current = current_device_activity()
                    if current is not None and current.allocator is not self.allocator:
                        raise UltraTemporalPause("Ultra original placement admission has a foreign allocator")
                    with (nullcontext(current) if current is not None else UltraDeviceActivity(self.allocator)) as activity:
                        with activity._operation("connected-original-source-admission"), activity._reactivate():
                            self._lease = self.host.resources.reserve_ram(262144 + 4096 * (nodes + buffers),
                                "Ultra connected actual adapter/buffer placement metadata and bounded source window")
                    witness = _FIRST_WITNESSES[self]
                    if (witness[0]() is not budget or budget is not self.result.domain._lease or budget.released
                            or _streamed_source_witness(self.result.module) != witness[1]):
                        raise RuntimeError("Ultra original raw source changed during its FIRST metadata callback")
                    borrowed = {id(module) for child in children for module in child.result.module.modules()}
                    all_records = _buffers(self.result.module)
                    self._all_records = all_records
                    _PLACEMENT_COUNTS[self] = nodes, buffers
                    cpu = tuple(record for record in all_records if record[2].device.type == "cpu")
                    _CPU_ORIGINS[self] = (tuple((weakref.ref(module), name, weakref.ref(value)) for module, name, value in cpu),
                        _cpu_signature(cpu), tuple((weakref.ref(value), _device_binding(value)) for _module, _name, value in all_records
                            if value.device.type != "cpu"),
                        tuple((weakref.ref(module), name, weakref.ref(value)) for module, name, value in all_records))
                    self._capture_source_schema()
                    self._source_records = tuple(record for record in all_records if id(record[0]) not in borrowed)
                    self._source_signature = _cpu_signature(self._source_records)
                    self._require_source()
                for child in children:
                    adapter = getattr(child, "_device_adapter", None)
                    if adapter is None: adapter = UltraNativeDeviceAdapter(child)
                    adapter.prepare(cancelled=cancelled)
                    with self._placement_freeze(): self._verify_child_return()
                    self._require_source()
                self._prepared_components()
                with self._placement_freeze():
                    self._require_source()
                    self._require_placed_image()
                    if cancelled is not None and cancelled(): raise InterruptedError("Ultra joined placement was cancelled while frozen")
                    self._require_source()
                    self._require_placed_image()
                    with self.result.domain.registry_read():
                        with UltraDeviceActivity(self.allocator, purpose="Ultra connected joined activity placement"):
                            bases, target_sources = {}, {}
                            # Reuse a constituent's actual placement whenever
                            # the original CPU physical storage was aliased by
                            # a real joined buffer. Do not upload a second copy.
                            for module, name, original in all_records:
                                actual = module._buffers.get(name)
                                if original.device.type == "cpu" and actual is not original:
                                    if (type(actual) is not torch.Tensor or actual.device != self.target
                                            or not self.allocator.owns_storage(actual) or tuple(actual.shape) != tuple(original.shape)
                                            or tuple(actual.stride()) != tuple(original.stride()) or actual.dtype != original.dtype
                                            or actual.storage_offset() != original.storage_offset()):
                                        raise RuntimeError("Ultra constituent placement changed an original physical alias")
                                    extent = actual.untyped_storage().nbytes() // actual.element_size()
                                    base = actual.detach().as_strided((extent,), (1,), 0).view(torch.uint8)
                                    key = original.untyped_storage()._cdata
                                    prior = bases.get(key)
                                    if prior is not None and prior.untyped_storage()._cdata != base.untyped_storage()._cdata:
                                        raise RuntimeError("Ultra independent placements split a genuine shared physical alias")
                                    target_id = base.untyped_storage()._cdata
                                    if target_id in target_sources and target_sources[target_id] != key:
                                        raise RuntimeError("Ultra placement merged distinct original mutable source storages")
                                    target_sources[target_id] = key
                                    bases[key] = base
                                    self._require_placed_image()
                            prepared = []
                            for module, name, value in self._source_records:
                                if cancelled is not None and cancelled(): raise InterruptedError("Ultra joined device placement was cancelled")
                                key = value.untyped_storage()._cdata
                                if key not in bases:
                                    extent = value.untyped_storage().nbytes() // value.element_size()
                                    source = value.detach().as_strided((extent,), (1,), 0).view(torch.uint8)
                                    bases[key] = self.allocator.from_cpu(source, device=self.target,
                                        purpose="Ultra actual connected joined activity storage")
                                    self._staging.append(bases[key])
                                    self._require_placed_image()
                                    target_id = bases[key].untyped_storage()._cdata
                                    if target_id in target_sources and target_sources[target_id] != key:
                                        raise RuntimeError("Ultra joined upload merged distinct original mutable source storages")
                                    target_sources[target_id] = key
                                target = bases[key].view(value.dtype).as_strided(tuple(value.shape), tuple(value.stride()), value.storage_offset())
                                prepared.append((module, name, value, target.detach().requires_grad_(value.requires_grad)))
                                self._require_placed_image()
                                self._require_original_cpu()
                            self._require_source()
                            if cancelled is not None and cancelled(): raise InterruptedError("Ultra joined placement was cancelled before publication")
                            self._require_source()
                            self._require_original_cpu()
                            self._require_placed_image()
                            receipt = self._prepared_components()
                            self._publication = tuple(prepared)  # Original/target custody BEFORE any field store.
                            self._require_placed_image()
                            for module, name, _original, target in self._publication: module._buffers[name] = target
                            _PREPARED[self] = receipt
                            committed = True
                            self._publication = ()
                            self._source_records, self._source_signature = (), ()
                            self._all_records = ()
                            _FIRST_WITNESSES.pop(self, None); _CPU_ORIGINS.pop(self, None)
                            _PLACED_IMAGES.pop(self, None); _PLACEMENT_COUNTS.pop(self, None)
                            _SOURCE_SCHEMAS.pop(self, None)
                            self._staging.clear()
                return self.require()
            except BaseException as error:
                raise UltraNativeDevicePreparationError(self, committed=committed, operation_error=error) from error
            finally: self._phase, self.host._phase = None, None

    def acknowledge_slow_restore(self, receipt):
        """Only the actual prepaid joint-publication ACK may refresh revisions.

        The source verifier retains its real restore execution receipts and
        proves current field/storage readback. No prepare flag, current shape
        or metadata record can mint this original-root restoration authority.
        """
        from .ultra_slow_state_snapshot import require_slow_device_restore_receipt
        with self._lock:
            allocator = require_slow_device_restore_receipt(receipt, self.host)
            self.require(prepared=False)
            if allocator is not self.allocator or self._phase is not None:
                raise UltraTemporalPause("Ultra connected restore ACK has another actual allocator/operation")
            stage = _RESTORE_ACKS.get(self)
            if stage is None:
                origin = _ORIGINS[self]
                members = tuple(reference()._device_adapter for reference in origin[5])
                prepared = []
                for member in members:
                    if type(member) is not UltraConnectedDeviceCoordinator or member.allocator is not allocator:
                        raise UltraTemporalPause("Ultra Root restore lost an original actual Composite coordinator")
                    member.require(prepared=False)
                    before = _PREPARED.get(member)
                    if before is None or tuple(item[0]() for item in before[0]) != member.constituents:
                        raise UltraTemporalPause("Ultra restore cannot create a missing original placement receipt")
                    after_singles = []
                    for host_ref, adapter_ref, old_revision in before[0]:
                        host, adapter = host_ref(), adapter_ref()
                        if (host is None or type(adapter) is not UltraNativeDeviceAdapter or host._device_adapter is not adapter
                                or adapter.host is not host or adapter.result is not host.result or not adapter.prepared or adapter._closed
                                or adapter._phase is not None or adapter.allocator is not allocator
                                or host.resources.device_allocator() is not allocator
                                or host.result.registry_domain._device_adapter is not adapter
                                or adapter._prepared_registry_revision != old_revision):
                            raise UltraTemporalPause("Ultra restore ACK cannot rebaseline a foreign constituent adapter")
                        after_singles.append((host_ref, adapter_ref, host.result.registry_domain.mutation_revision))
                    after = (tuple(after_singles), tuple((host_ref, host_ref().result.domain.mutation_revision)
                        for host_ref, _revision in before[1]))
                    prepared.append((weakref.ref(member), before, after))
                # One same-receipt metadata plan precedes the FIRST revision
                # store, including all nested coordinators borrowing Singles.
                stage = (weakref.ref(receipt), tuple(prepared))
                _RESTORE_ACKS[self] = stage
            elif stage[0]() is not receipt:
                raise UltraTemporalPause("Ultra pending device ACK belongs to another actual joint restore")
            for member_ref, before, after in stage[1]:
                member = member_ref()
                if member is None or _PREPARED.get(member) is not before and _PREPARED.get(member) is not after:
                    raise UltraTemporalPause("Ultra retained restore ACK lost its original/candidate placement pair")
                member.require(prepared=False)
                for old, new in zip(before[0], after[0]):
                    host, adapter = old[0](), old[1]()
                    if (host is None or host._device_adapter is not adapter or adapter.allocator is not allocator
                            or host.result.registry_domain._device_adapter is not adapter
                            or host.result.registry_domain.mutation_revision != new[2]
                            or adapter._prepared_registry_revision not in (old[2], new[2])):
                        raise UltraTemporalPause("Ultra actual partial restore revision ACK changed its original pair")
            # The closed Source guard above already checks the full addressed
            # neural family. Include regenerated fixed buffers in this exact
            # physical ownership check before acknowledging ANY revision.
            if any(value.device != self.target or not allocator.owns_storage(value)
                    for _module, _name, value in _buffers(self.result.module)):
                raise UltraTemporalPause("Ultra restored Composite contains unowned or unplaced activity storage")
            for member_ref, _before, after in stage[1]:
                member = member_ref()
                for host_ref, adapter_ref, revision in after[0]:
                    adapter_ref()._prepared_registry_revision = revision
                _PREPARED[member] = after
            self.require()
            _RESTORE_ACKS.pop(self)
            return self

    def reclaim_for_context(self, device, needed, *, cancelled=None):
        self.require()
        if self.allocator.canonical(self.allocator.native_target(device)) != self.allocator.canonical(self.target) or type(needed) is not int or not 0 <= needed < 1 << 53:
            raise UltraTemporalPause("Ultra connected reclaim requires its exact supported device/byte request")
        if cancelled is not None and cancelled(): raise InterruptedError("Ultra connected context reclaim was cancelled")
        with self.domain_activity() as activity:
            with activity._operation("connected-context-reclaim"), activity._reactivate():
                return self.allocator.reclaim_for_context(device, needed, cancelled=cancelled)

    def require_context_capacity(self, device, needed):
        self.require()
        if self.allocator.canonical(self.allocator.native_target(device)) != self.allocator.canonical(self.target):
            raise UltraTemporalPause("Ultra connected context cannot substitute another accelerator")
        with self.domain_activity() as activity:
            with activity._operation("connected-context-capacity"), activity._reactivate():
                return self.allocator.require_context_capacity(device, needed)

    def retry_cleanup(self):
        with self._lock:
            if self in _CLOSED: return
            if self._phase is not None: raise RuntimeError("Ultra connected device cleanup cannot reenter placement")
            current = current_device_activity()
            if current is not None and current.allocator is not self.allocator:
                raise RuntimeError("Ultra connected cleanup has a foreign activity allocator")
            with (nullcontext(current) if current is not None else UltraDeviceActivity(self.allocator)) as activity:
                if self._readback is not None:
                    self._readback.retry_cleanup()
                    self._readback = None
                with activity._operation("connected-device-retirement"), activity._reactivate():
                    self.allocator.retry_cleanup()

    def close(self):
        with self._lock:
            if self in _CLOSED: return
            if self._phase is not None or not self.result._closed:
                raise RuntimeError("Ultra joined buffers retire only after their actual forest closes")
            self._phase = "close"
            try:
                if self._readback is not None:
                    self._readback.retry_cleanup()
                    self._readback = None
                # Withdraw ONLY real Composite-owned buffers. Constituents
                # retain their own untouched adapter/host close lifetimes.
                borrowed = {id(module) for child in (*self.host.parent_hosts, self.host.bridge_host)
                    for module in child.result.module.modules()}
                for module, name, value in _buffers(self.result.module):
                    if id(module) not in borrowed and value.device.type != "cpu":
                        if not self.allocator.owns_storage(value): raise RuntimeError("Ultra joined close refuses foreign device storage")
                        module._buffers[name] = None
                self._publication = ()
                self._source_records, self._source_signature = (), ()
                self._all_records = ()
                _FIRST_WITNESSES.pop(self, None); _CPU_ORIGINS.pop(self, None)
                _PLACED_IMAGES.pop(self, None); _PLACEMENT_COUNTS.pop(self, None)
                _SOURCE_SCHEMAS.pop(self, None)
                self._staging.clear()
                current = current_device_activity()
                if current is not None and current.allocator is not self.allocator:
                    raise RuntimeError("Ultra joined close cannot use foreign device activity")
                with (nullcontext(current) if current is not None else UltraDeviceActivity(self.allocator)) as activity:
                    with activity._operation("connected-device-final-retirement"), activity._reactivate():
                        self.allocator.retry_cleanup()
                if self._lease is not None: self._lease.release(); self._lease = None
                _PREPARED.pop(self, None)
                _RESTORE_ACKS.pop(self, None)
                _CLOSED.add(self)
                self._closed = True
            finally: self._phase = None


__all__ = ["UltraConnectedDeviceCoordinator"]
