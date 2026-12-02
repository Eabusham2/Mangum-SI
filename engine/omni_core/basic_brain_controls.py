"""Closed actual Basic RoPE/tool DATA allocations, never learned masters.

Only the genuine six-root constructor enrolls modules. Actual source callers
produce their replacements under the original policy, before allocation;
runtime inventory accepts only those privately recorded field publications.
There is no callable registry, Source issuer, alternate model or optimizer.
"""
from __future__ import annotations

from contextvars import ContextVar
import math
import threading
import weakref

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .basic_best_work_reads import host_read
from .basic_packed_owner import (_BasicOutputStorage, _Fence, _tensor_binding, _safe_bytes,
    BasicOwnerCleanupPending, BasicSourceIntegrityError)
from . import basic_tables as T
from .bounded_tensor_io import BoundedTensorFile


_KEY = object()
_MODULES, _FIELDS, _NAMESPACE = (weakref.WeakKeyDictionary() for _ in range(3))
_NAMESPACE_COPIES = weakref.WeakKeyDictionary()
_COUNTER_FIELDS = {"tool": ("training_steps", "internal_training_steps", "experience_updates"),
    "argument": ("training_steps", "grounded_steps", "grounded_route_updates")}
_ACTIVE = ContextVar("omni_actual_basic_nonweight_publication", default=None)
_ENDING = ContextVar("omni_actual_basic_nonweight_producer_end", default=None)
_CUSTODY = set()
_COMPLETED_PUBLICATIONS = weakref.WeakKeyDictionary()
_RETIRED = weakref.WeakSet()
_NAMESPACE_RESTORED = weakref.WeakSet()
_BOUNDED_CONTROL_COPY = BoundedTensorFile.copy_into


def _record(module, owner):
    result = []
    for name in _MODULES[module][1]:
        value = module._buffers[name]; binding = _tensor_binding(value)
        counter = name == "grounded_route_updates"
        result.append((name, weakref.ref(value), binding[:-1] if counter else binding,
            None if counter else owner._digest(value)))
    return tuple(result)


def _require(module, owner):
    original = _FIELDS.get(module)
    if original is None: raise TypeError("Basic runtime controls lack actual constructor/publication custody")
    for name, reference, binding, digest in original:
        value = module._buffers.get(name)
        if value is not reference() or value is None:
            raise BasicSourceIntegrityError("Basic control field was replaced outside its actual admitted publisher")
        actual = _tensor_binding(value)
        if (actual[:-1] if name == "grounded_route_updates" else actual) != binding or digest is not None and owner._digest(value) != digest:
            raise BasicSourceIntegrityError("Basic original runtime control storage/bytes changed")


def register_basic_brain_control_roots(domain, roots):
    from .basic_brain_factory import _BUILD
    from . import model
    backend = _BUILD.get()
    connected=backend is None
    if connected:
        from .basic_connected_plan import connected_constructor_for
        backend=connected_constructor_for(domain)
        from .connected_regions import ConnectedToolRouteHead,ConnectedArgumentHead
    if backend is None or backend.domain is not domain: raise TypeError("Basic controls enroll only during their actual root constructors")
    owner = domain._children[0]
    for prefix, root in roots.items():
        for path, module in root.named_modules():
            name = prefix + ("." + path if path else "")
            if type(module) is model.RotaryEmbedding: fields, kind = ("cos", "sin"), "rotary"
            elif type(module) is model.ToolRouteHead or connected and type(module)is ConnectedToolRouteHead: fields, kind = ("route_keys", "route_features", "experience_event_keys"), "tool"
            elif type(module) is model.ActionArgumentHead or connected and type(module)is ConnectedArgumentHead: fields, kind = ("route_keys", "grounded_route_updates"), "argument"
            else: continue
            if module in _MODULES: raise TypeError("Basic actual control module was enrolled twice")
            _MODULES[module] = weakref.ref(owner), fields, kind, name, weakref.ref(domain)
            _FIELDS[module] = _record(module, owner)


def register_basic_brain_growth_controls(scope):
    from .basic_brain_growth import require_basic_brain_growth, _CURRENT
    from . import model
    require_basic_brain_growth(scope).require_active()
    if _CURRENT.get() is not scope or scope.event is None or scope.cursor != len(scope.requests):
        raise TypeError("Basic grown control enrollment requires actual completed child constructors")
    owner = scope.domain._children[0]
    for prefix, root in scope.modules.items():
        for path, module in root.named_modules():
            if type(module) is not model.RotaryEmbedding: continue
            if module in _MODULES: raise RuntimeError("Basic new depth controls were enrolled twice")
            name = prefix + ("." + path if path else "")
            _MODULES[module] = weakref.ref(owner), ("cos", "sin"), "rotary", name, weakref.ref(scope.domain)
            _FIELDS[module] = _record(module, owner)


def retire_basic_brain_growth_controls(scope, actor):
    from .basic_brain_growth import require_basic_brain_growth_retirement
    require_basic_brain_growth_retirement(scope, actor)
    if scope.retirement_actor is not actor:
        raise TypeError("Basic new depth controls require their exact original retirement actor")
    for prefix, root in scope.modules.items():
        for path, module in root.named_modules():
            original = _MODULES.get(module)
            if original is None: continue
            if original[3] != prefix + ("." + path if path else "") or original[4]() is not scope.domain:
                raise RuntimeError("Basic grown control cleanup refuses foreign enrollment")
            for name, reference, _binding, _digest in _FIELDS[module]:
                current = module._buffers.get(name)
                if current is reference(): module._buffers[name] = None
                elif current is not None: raise RuntimeError("Basic grown control cleanup refuses foreign storage")
            _FIELDS.pop(module, None); _MODULES.pop(module, None)


def retire_basic_brain_growth_namespace_controls(namespace):
    from .basic_brain_growth import basic_brain_growth_namespace_added
    for event in basic_brain_growth_namespace_added(namespace):
        for prefix, reference in event.roots:
            root = reference()
            if root is None: continue
            for path, module in root.named_modules():
                original = _MODULES.get(module)
                if original is None: continue
                if (original[3] != prefix + ("." + path if path else "")
                        or original[4]() is not namespace.private_domain):
                    raise RuntimeError("Basic private grown controls have a foreign enrollment")
                for name, field, _binding, _digest in _FIELDS[module]:
                    current = module._buffers.get(name)
                    if current is field(): module._buffers[name] = None
                    elif current is not None: raise RuntimeError("Basic private grown controls retain foreign storage")
                _FIELDS.pop(module, None); _MODULES.pop(module, None)


def _binding(module):
    original = _MODULES.get(module)
    if original is None: return None
    owner = original[0]()
    from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
    domain = _OWNER_DOMAINS.get(owner) or original[4]()
    require_basic_domain(domain)
    if owner not in domain._children: raise TypeError("Basic control module lost its actual canonical runtime anchor")
    _require(module, owner)
    return domain, owner, original


def require_basic_brain_control_fields(domain):
    for module, original in tuple(_MODULES.items()):
        owner = original[0]()
        if owner in domain._children: _require(module, owner)


def _restore_reader_state(reader, keys):
    # Only actual control extents live here; learned streams stay the
    # original loader's responsibility, never a decoded cache.
    return (id(reader.path), reader.path, reader.chunk_bytes, id(reader.specs), tuple(
        (key, id(reader.specs[key]), reader.specs[key].shape, reader.specs[key].dtype,
            reader.specs[key].offset, reader.specs[key].byte_count) for key in keys))


class _BasicControlStorage(_BasicOutputStorage):
    def __init__(self, frame):
        frame.storage = self  # Actual pre-return custody before base stores.
        super().__init__(frame.owner)
        self.policy, self.frame, self.grant_field = frame.domain.policy, frame, "lease"
        T._RAM_OWNERS.add(self)
    def close(self):
        if _ENDING.get() is not self.frame: raise RuntimeError("Basic control producer ends only at its own actual publication frontier")
        super().close()
    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            if not self.owner._releasing_outputs: raise RuntimeError("Basic unknown control allocation requires exact owner cleanup")
            pending.close()
        super().retry_cleanup()
        if self.lease is None and not self.active and self.frame is not None:
            _CUSTODY.discard(self.frame); self.frame = None


class _Publication:
    def __init__(self, key, module, *, namespace=None, private=None, restore_source=None):
        if key is not _KEY: raise TypeError("Basic control publications have no public issuer")
        binding = _binding(module)
        if binding is None: raise TypeError("Basic control publisher has no actual module constructor")
        self.domain, self.owner, self.original = binding
        from .basic_host_phase import basic_host_projection_entry
        basic_host_projection_entry(self.owner)
        if namespace is not None:
            from .basic_training_namespace import require_basic_namespace_preparation
            require_basic_namespace_preparation(namespace)
            if namespace.private_domain is not private: raise TypeError("Basic control copy has another namespace")
            self.domain = private
        self.namespace, self.module, self.thread = namespace, module, threading.get_ident()
        self.restore_source = restore_source
        self.restore_reader, self.restore_reader_origin, self.restore_copy, self.restore_keys = None, None, None, ()
        if restore_source is not None:
            from .basic_brain_restore import require_basic_brain_restore_guard
            from .bounded_tensor_io import BoundedTensorFile
            require_basic_brain_restore_guard(restore_source, self.domain)
            if namespace is not None or self.domain._restore_guard is not restore_source:
                raise TypeError("Basic saved control publisher has another actual source")
            self.restore_reader = restore_source.core_reader
            if type(self.restore_reader) is not BoundedTensorFile:
                raise TypeError("Basic saved controls lost their original bounded tensor reader")
            self.restore_keys = tuple(record["key"] for record in restore_source.record["controls"])
            self.restore_reader_origin = _restore_reader_state(self.restore_reader, self.restore_keys)
            self.restore_copy = _BOUNDED_CONTROL_COPY
        fields = self.original[1]
        if namespace is not None:
            fields = tuple(dict.fromkeys((*fields, *_COUNTER_FIELDS.get(self.original[2], ()))))
        self.before = tuple((name, module._buffers[name]) for name in fields)
        self.before_state = tuple((value, _tensor_binding(value), self.owner._digest(value)) for _name, value in self.before)
        self.field_origin, self.new_origin, self.new = _FIELDS[module], None, {}
        self.family = tuple((owner, owner._metadata(), owner._canonical_state, owner._canonical_digest) for owner in self.domain._children)
        self.fence, self.inputs, self.input_state = None, (), ()
        self.copy_fences, self.verified_copies = [], []
        self.closed, self.closing = False, False
        self.storage = None
        _CUSTODY.add(self)
        try: _BasicControlStorage(self)  # BEFORE quota can create a row.
        except BaseException as error:
            ticket = self.storage
            # This constructor contains no reserve/prepare call. Only its own
            # partial metadata is withdrawn; unknown admissions are retained.
            metadata_only = ticket is None or ticket not in T._RAM_PENDING and getattr(ticket, "lease", None) is None
            if ticket is not None and metadata_only:
                from .basic_packed_owner import _OUTPUT_CUSTODY
                self.owner._outputs[:] = [item for item in self.owner._outputs if item is not ticket]
                _OUTPUT_CUSTODY.discard(ticket); T._RAM_OWNERS.discard(ticket)
            if metadata_only: _CUSTODY.discard(self)
            error.retirement_owner = self.owner if metadata_only else self
            raise
    def require(self):
        if threading.get_ident() != self.thread: raise RuntimeError("Basic control publication has another actual thread")
        if self.namespace is not None:
            from .basic_training_namespace import require_basic_namespace_preparation
            require_basic_namespace_preparation(self.namespace)
        if self.restore_source is not None:
            from .basic_brain_restore import require_basic_brain_restore_guard
            from .bounded_tensor_io import BoundedTensorFile
            require_basic_brain_restore_guard(self.restore_source, self.domain)
            method = self.restore_reader.copy_into
            if (self.restore_source.core_reader is not self.restore_reader
                    or _restore_reader_state(self.restore_reader, self.restore_keys) != self.restore_reader_origin
                    or BoundedTensorFile.copy_into is not self.restore_copy
                    or getattr(method, "__self__", None) is not self.restore_reader
                    or getattr(method, "__func__", None) is not self.restore_copy):
                raise BasicSourceIntegrityError("Basic saved control reader/copy target changed in its admission callback")
        for owner, metadata, state, raw in self.family:
            if owner._metadata() != metadata or owner._canonical_state is not state or owner._digests() != raw:
                raise BasicSourceIntegrityError("Basic control callback changed the original learned owner family")
        for value, binding, digest in self.input_state:
            if _tensor_binding(value) != binding or self.owner._digest(value) != digest:
                raise BasicSourceIntegrityError("Basic control publication input changed during admission")
        for value, binding, digest in self.before_state:
            if _tensor_binding(value) != binding or self.owner._digest(value) != digest:
                raise BasicSourceIntegrityError("Basic original control DATA changed in a publication callback")
        for value, binding, digest in self.verified_copies:
            if _tensor_binding(value) != binding or self.owner._digest(value) != digest:
                raise BasicSourceIntegrityError("Basic earlier saved control changed in a later source-copy callback")
        expected = self.new_origin if self.new_origin is not None and _FIELDS.get(self.module) is self.new_origin else self.field_origin
        if _FIELDS.get(self.module) is not expected: raise RuntimeError("Basic control source publication was replaced by another actor")
        if expected is self.field_origin:
            for name, value in self.before:
                current = self.module._buffers.get(name)
                if current is not value and current is not self.new.get(name):
                    raise RuntimeError("Basic control cleanup refuses a foreign field replacement")
        else: _require(self.module, self.owner)
    def prepare(self, amount, inputs=()):
        if _ACTIVE.get() is not self: raise RuntimeError("Basic actual control admission lacks its lexical publisher")
        step = self.domain._learning_step
        expected_phase = "ready" if step is None else "basic-batch"
        if (self.restore_source is None and self.namespace is None and (self.domain._phase != expected_phase or self.domain._busy)
                or any(owner._active_source is not None or owner._active_update is not None for owner in self.domain._children)):
            raise RuntimeError("Basic control publication cannot borrow an actual active model Source")
        if self.restore_source is not None and (not self.domain._restoring or self.domain._phase != "deferred"
                or self.domain._busy or any(owner._canonical_digest is None for owner in self.domain._children)):
            raise RuntimeError("Basic saved controls require actual complete unpublished canonical readback")
        if step is not None and (step._admitting or step._closing or step._failed):
            raise RuntimeError("Basic control publication cannot reenter an actual learner callback")
        if step is not None:
            from .basic_learning import _ACTIVE as learning_active, require_basic_learning_step
            require_basic_learning_step(step)
            if learning_active.get() is not step or step.phase != "collecting":
                raise RuntimeError("Basic control publication has another original lexical learner phase")
        self.inputs = tuple(inputs)
        self.input_state = tuple((value, _tensor_binding(value), self.owner._digest(value)) for value in self.inputs)
        values = tuple(value for _name, value in self.before) + self.inputs + tuple(
            value for owner in self.domain._children for _name, value in owner._canonical())
        self.fence = _Fence(values); self.fence.enter()
        self.require()
        from .basic_control_batch import control_publication_callback
        with control_publication_callback(self):
            T._reserve(self.storage, _safe_bytes(amount), "Basic admitted derived/route control publication")
        self.require()
    def publish(self, values):
        self.require()
        allowed = tuple(name for name, _value in self.before) if self.namespace is not None else self.original[1]
        if type(values) is not dict or not values or not set(values) <= set(allowed):
            raise TypeError("Basic actual control publisher has another closed field set")
        canonical = {value.untyped_storage()._cdata for owner in self.domain._children for _name, value in owner._canonical()}
        for name, value in values.items():
            _tensor_binding(value)
            if value.untyped_storage()._cdata in canonical: raise TypeError("Basic nonweight control aliases learned canonical bytes")
            self.storage.bind(value)
        self.new = values
        for name, value in values.items(): self.module._buffers[name] = value
        self.new_origin = _record(self.module, self.owner)
        _FIELDS[self.module] = self.new_origin  # One final private publication receipt.
        if self.namespace is not None:
            copies = _NAMESPACE_COPIES.setdefault(self.namespace, weakref.WeakKeyDictionary())
            copies[self.module] = tuple((name, weakref.ref(value), _tensor_binding(value)[:-1])
                for name, value in values.items() if name not in self.original[1])
        self.require()
    def finish(self):
        if self.closed:
            require_basic_control_publication_finished(self)
            return
        if self.closing: raise RuntimeError("Basic control retirement cannot reenter itself")
        self.closing = True
        try:
            if self.new_origin is None or _FIELDS.get(self.module) is not self.new_origin:
                for name, value in self.before:
                    current = self.module._buffers.get(name)
                    if current is self.new.get(name): self.module._buffers[name] = value
                    elif current is not value: raise RuntimeError("Basic partial control publication retains a foreign field")
            while self.copy_fences:
                fence = self.copy_fences[-1]
                if fence.active and _get_current_dispatch_mode() is not fence.mode:
                    raise RuntimeError("Basic saved controls await their exact source-copy LIFO cleanup")
                if fence.active: fence.close()
                self.copy_fences.pop()
            if self.fence is not None and self.fence.active:
                if _get_current_dispatch_mode() is not self.fence.mode:
                    raise RuntimeError("Basic control awaits exact nested dispatch cleanup")
                self.fence.close(); self.fence = None
            token = _ENDING.set(self)
            try: self.storage.close()
            finally: _ENDING.reset(token)
            self.before, self.before_state, self.new, self.inputs, self.input_state, self.family = (), (), {}, (), (), ()
            self.verified_copies, self.restore_source = [], None
            self.restore_reader, self.restore_reader_origin, self.restore_copy, self.restore_keys = None, None, None, ()
            if self not in T._RAM_PENDING and self.storage not in T._RAM_PENDING:
                self.storage.frame = None; _CUSTODY.discard(self)
            # The actual producer close and all original fences returned.
            # A mutable ``closed`` attribute is never that RETURN witness.
            _COMPLETED_PUBLICATIONS[self] = (weakref.ref(self.module), weakref.ref(self.domain),
                self.field_origin, self.new_origin, self.thread)
            self.closed = True
        finally: self.closing = False
    def retry_cleanup(self):
        self.finish()
        step = self.domain._learning_step
        if step is None: self.owner.retry_cleanup()
        else: self.owner._cleanup_learning_outputs(step)


def require_basic_control_publication_finished(frame):
    receipt = _COMPLETED_PUBLICATIONS.get(frame)
    if (type(frame) is not _Publication or receipt is None or not frame.closed
            or receipt[0]() is not frame.module or receipt[1]() is not frame.domain
            or receipt[2] is not frame.field_origin or receipt[3] is not frame.new_origin
            or receipt[4] != threading.get_ident() or frame.thread != receipt[4]):
        raise BasicSourceIntegrityError("Basic control producer has no original completed finish receipt")
    return frame


def _run(module, operation, arguments=(), *, namespace=None, private=None, restore_source=None):
    if _ACTIVE.get() is not None: raise RuntimeError("Basic control publication cannot recursively reenter")
    frame = _Publication(_KEY, module, namespace=namespace, private=private, restore_source=restore_source); token = _ACTIVE.set(frame)
    error = None
    control_batch = None
    try:
        if namespace is None and restore_source is None and frame.original[2] in ("tool", "argument"):
            from .basic_control_batch import retain_basic_control_publication
            control_batch = retain_basic_control_publication(frame)
        if operation == "rotary-trim":
            value, = arguments; amount, inputs = 65536 + 24 * value * module.inverse_frequency.numel(), ()
        elif operation == "rotary-cache":
            target, = arguments; amount, inputs = 65536 + 24 * target * module.inverse_frequency.numel() + target * 4, ()
        elif operation == "tool-route":
            rows = module.route_keys.shape[0] + 1; amount, inputs = 65536 + 3 * rows * (32 + 4096), ()
        elif operation == "argument-route":
            rows = module.route_keys.shape[0] + 1; amount, inputs = 65536 + 3 * rows * 40, ()
        elif operation == "experience":
            key, = arguments; amount, inputs = 65536 + 3 * (module.experience_event_keys.shape[0] + 1) * 32, (key,)
        elif operation == "namespace-copy" and namespace is not None:
            amount, inputs = 65536 + 3 * sum(value.untyped_storage().nbytes() for _name, value in frame.before), ()
        elif operation == "restore-controls" and restore_source is not None:
            reader, records = arguments
            amount, inputs = 65536 + 3 * sum(record["bytes"] for record in records), ()
        else: raise TypeError("Basic control operation is not an implemented closed source caller")
        frame.prepare(amount, inputs)
        result = None
        if operation == "rotary-trim":
            values = {"cos": module.cos[:value].clone(), "sin": module.sin[:value].clone()}
        elif operation == "rotary-cache":
            positions = torch.arange(target, dtype=torch.float32)
            angles = torch.outer(positions, module.inverse_frequency)
            values = {"cos": angles.cos(), "sin": angles.sin()}
        elif operation == "tool-route":
            tool_id, action = arguments
            existing = module.route_index(tool_id, action)
            if existing is not None: values, result = None, existing
            else:
                if frame.domain._learning_step is None or control_batch is None:
                    raise RuntimeError("Basic new structural route enrollment requires its original captured Root controls")
                key = torch.tensor([list(module.identity(tool_id, action))], dtype=torch.uint8)
                features = module.encode(tool_id + " " + action)
                values = {"route_keys": torch.cat((module.route_keys, key)), "route_features": torch.cat((module.route_features, features[None]))}
                result = rows - 1
        elif operation == "argument-route":
            from .model import ToolRouteHead
            tool_id, action = arguments
            key = torch.tensor(list(ToolRouteHead.identity(tool_id, action)), dtype=torch.uint8)
            found = (module.route_keys == key).all(-1).nonzero().flatten()
            if found.numel(): values, result = None, int(found[0])
            else:
                if frame.domain._learning_step is None or control_batch is None:
                    raise RuntimeError("Basic new structural argument enrollment requires its original captured Root controls")
                values = {"route_keys": torch.cat((module.route_keys, key[None])),
                    "grounded_route_updates": torch.cat((module.grounded_route_updates, torch.zeros((1,), dtype=torch.int64)))}
                result = rows - 1
        elif operation == "experience":
            if frame.domain._learning_step is None or control_batch is None:
                raise RuntimeError("Basic confirmed event publication requires the same original Root controls")
            values = {"experience_event_keys": torch.cat((module.experience_event_keys, key[None]))}
        elif operation == "restore-controls":
            destinations = {}
            for record in records:
                name = record["key"].rsplit(".", 1)[1]
                if name in frame.original[1]:
                    value = torch.empty(tuple(record["shape"]), dtype=reader.specs[record["key"]].dtype)
                    frame.new[name] = value
                    frame.storage.bind(value)  # Own actual storage BEFORE any copy callback.
                else: value = module._buffers[name]  # Fixed control identities never rebase.
                frame.restore_copy(reader, record["key"], value, on_chunk=lambda *_args: frame.require())
                frame.require()
                digest = frame.owner._digest(value)
                if digest.hex() != record["sha256"]:
                    raise BasicSourceIntegrityError("Basic saved control differs from its original selected source bytes")
                # Do not hash/seal an empty/uninitialized destination early.
                # Only an actual completed copy joins later-copy protection.
                frame.verified_copies.append((value, _tensor_binding(value), digest))
                fence = _Fence((value,)); frame.copy_fences.append(fence); fence.enter()
                destinations[record["key"]] = value
            values, result = frame.new, destinations
        else: values = {name: value.clone() for name, value in frame.before}
        if values is not None: frame.publish(values)
        return result
    except BaseException as failure:
        error = failure; failure.retirement_owner = frame
        raise
    finally:
        try:
            frame.finish()
            if control_batch is not None:
                from .basic_control_batch import finish_basic_control_publication
                finish_basic_control_publication(frame)
        except BaseException as cleanup:
            cleanup.retirement_owner = frame
            if error is not None: cleanup.operation_error = error
            raise
        finally: _ACTIVE.reset(token)
        # Old data/storage and a no-change lookup promise retire through the
        # ORIGINAL owner's real cleanup Source, never via an eager finalizer.
        # Current published aliases keep their own exact promise resident.
        if restore_source is None:
            step = frame.domain._learning_step
            if step is None: frame.owner.retry_cleanup()
            else: frame.owner._cleanup_learning_outputs(step)


def basic_rotary_configure(module, max_seq_len):
    binding = _binding(module)
    if binding is None: return False
    value = max(1, int(max_seq_len))
    if module.cached_seq_len > value:
        _run(module, "rotary-trim", (value,))
    module.max_seq_len = value
    return True


def basic_rotary_ensure(module, sequence, device):
    borrowed = host_read("rotary", module, sequence, device)
    if borrowed is not NotImplemented: return borrowed
    binding = _binding(module)
    if binding is None: return False
    if torch.device(device).type != "cpu": raise RuntimeError("Basic derived RoPE activity is CPU-only")
    sequence = int(sequence)
    if sequence > module.max_seq_len: raise ValueError("attention sequence exceeds configured context capacity")
    if sequence <= module.cached_seq_len: return True
    target = min(module.max_seq_len, max(sequence, max(16, module.cached_seq_len * 2)), module.max_cached_tokens)
    _run(module, "rotary-cache", (target,))
    return True


def _structural_entry(module):
    # Existing-route lookup remains a read inside the real Step. Only the
    # actual admitted operation may decide that NEW structure is required.
    return _binding(module)


def basic_register_tool_route(module, tool_id, action):
    binding = _structural_entry(module)
    if binding is None: return NotImplemented
    return _run(module, "tool-route", (tool_id, action))


def basic_register_argument_route(module, tool_id, action):
    binding = _structural_entry(module)
    if binding is None: return NotImplemented
    return _run(module, "argument-route", (tool_id, action))


def basic_record_tool_experience(module, event_key):
    binding = _structural_entry(module)
    if binding is None: return False
    if _tensor_binding(event_key)[4] != "torch.uint8" or tuple(event_key.shape) != (32,):
        raise ValueError("Basic confirmed event identity needs its actual CPUU8 32-byte key")
    _run(module, "experience", (event_key,))
    return True


def prepare_basic_brain_restore_controls(domain, source, reader):
    """Copy/publish only the genuine selected Root's closed saved controls.

    Dynamic rows receive real preallocation admission and private publication
    receipts AFTER bounded copy/raw readback. Fixed scalar/control tensors
    retain their actual constructor identities. This returns already-loaded
    destinations for the Source's independent final readback, not a second
    load request or permission to adopt caller-provided tensors.
    """
    from .basic_brain_restore import require_basic_brain_restore_guard
    from .basic_brain_factory import require_basic_brain_forest, _dynamic_control
    from .basic_packed_owner import BasicPackedOwner
    from .bounded_tensor_io import BoundedTensorFile
    require_basic_brain_restore_guard(source, domain)
    if (type(reader) is not BoundedTensorFile or source.core_reader is not reader
            or not 8 <= reader.chunk_bytes <= 65536 or domain._restore_guard is not source
            or domain._phase != "deferred" or domain._busy):
        raise TypeError("Basic saved control load requires its actual original deferred Root reader")
    require_basic_brain_forest(domain)
    expected = {}
    for name, module in domain._nodes.items():
        if type(module) is BasicPackedOwner or name == "router" or name.startswith("router."): continue
        for field, value in module._buffers.items():
            if value is not None and field not in module._non_persistent_buffers_set:
                expected[(name + "." if name else "") + field] = module, field, value
    records = source.record["controls"]
    if (type(records) is not list or len(records) != len(expected) or any(type(item) is not dict for item in records)
            or any(type(item.get("key")) is not str for item in records)
            or len({item["key"] for item in records}) != len(expected) or {item["key"] for item in records} != set(expected)):
        raise ValueError("Basic saved controls differ from the exact actual persistent six-root closure")
    groups = {}
    for record in records:
        key = record["key"]; module, field, value = expected[key]
        shape = record.get("shape"); spec = reader.specs.get(key)
        original = _MODULES.get(module)
        if (set(record) != {"key", "dtype", "shape", "bytes", "sha256"} or type(shape) is not list
                or any(type(n) is not int or n < 0 for n in shape) or len(shape) != value.ndim
                or type(record["bytes"]) is not int or record["bytes"] != _safe_bytes(value.element_size() * math.prod(shape))
                or record["dtype"] != str(value.dtype) or spec is None or spec.shape != tuple(shape)
                or spec.dtype != value.dtype or spec.byte_count != record["bytes"]
                or type(record["sha256"]) is not str or len(record["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in record["sha256"])
                or original is None or original[4]() is not domain
                or (tuple(shape[1:]) != tuple(value.shape[1:]) if _dynamic_control(key) == "typed-route-control"
                    else tuple(shape) != tuple(value.shape))):
            raise ValueError("Basic saved control changed its original typed field/shape/source extent")
        groups.setdefault(module, []).append(record)
    # Closed pair geometry is checked BEFORE the first allocation callback.
    by_key = {item["key"]: item for item in records}
    for first, second in (("decoder.tool_route_head.route_keys", "decoder.tool_route_head.route_features"),
            ("decoder.action_argument_head.route_keys", "decoder.action_argument_head.grounded_route_updates")):
        if by_key[first]["shape"][0] != by_key[second]["shape"][0]:
            raise ValueError("Basic saved route identities/features/counters have different row frontiers")
    result = {}
    for module, items in groups.items():
        require_basic_brain_restore_guard(source, domain)
        require_basic_brain_control_fields(domain)
        result.update(_run(module, "restore-controls", (reader, tuple(items)), restore_source=source))
    require_basic_brain_restore_guard(source, domain)
    require_basic_brain_forest(domain)
    return result


def require_basic_brain_control_quiescence(domain):
    current = _ACTIVE.get()
    if current is not None and current.domain is domain:
        raise RuntimeError("Basic domain cannot retire inside its actual nonweight allocation/publication")


def require_basic_brain_control_namespace_quiescence(namespace):
    current = _ACTIVE.get()
    if current is not None and (current.namespace is namespace or current.domain is namespace.private_domain):
        raise RuntimeError("Basic namespace cannot retire inside its actual control allocation/publication")


def basic_brain_projection_entry(owner, step=None):
    current = _ACTIVE.get()
    if current is not None and owner in current.domain._children:
        raise RuntimeError("Basic quota callback cannot borrow a canonical projection during control publication")


def basic_brain_control_output_pending(value):
    return type(value) is _BasicControlStorage and value in T._RAM_PENDING


def retire_basic_brain_controls(domain):
    require_basic_brain_control_quiescence(domain)
    if domain._phase != "closing": raise RuntimeError("Basic controls retire only in actual domain disposal")
    for frame in tuple(_CUSTODY):
        if frame.domain is domain: frame.finish()
    for module, original in tuple(_MODULES.items()):
        if original[0]() not in domain._children: continue
        for name, reference, _binding, _digest in _FIELDS.get(module, ()):
            if module._buffers.get(name) is reference(): module._buffers[name] = None
            elif module._buffers.get(name) is not None: raise RuntimeError("Basic control disposal refuses a foreign replacement")
        _FIELDS.pop(module, None); _MODULES.pop(module, None)
    _RETIRED.add(domain)


def prepare_basic_brain_control_namespace(namespace, private):
    from .basic_training_namespace import require_basic_namespace_preparation, require_basic_namespace_tree
    require_basic_namespace_preparation(namespace); require_basic_namespace_tree(namespace, private)
    if namespace not in _NAMESPACE: basic_brain_control_namespace_originals(namespace)
    require_basic_brain_control_namespace(namespace)
    for reference, _owner, _fields, _origin, _states in _NAMESPACE[namespace]:
        module = reference()
        if module is None: raise RuntimeError("Basic original control module retired during its private preparation")
        _run(module, "namespace-copy", namespace=namespace, private=private)


def retire_basic_brain_control_namespace(namespace):
    records = _NAMESPACE.get(namespace)
    if records is None: return
    from .basic_training_namespace import BasicTrainingNamespace, _ISSUED
    private = namespace.private_domain
    if (type(namespace) is not BasicTrainingNamespace or namespace not in _ISSUED or namespace.phase not in ("active", "failed", "closing")
            or private is None or private._learning_step is not None or private._batch_snapshot is not None):
        raise RuntimeError("Basic private control restoration lacks its actual quiescent namespace")
    require_basic_brain_control_quiescence(private)
    require_basic_brain_control_namespace(namespace)
    for reference, _owner, fields, original, _states in records:
        module = reference()
        if module is None: raise RuntimeError("Basic private control module retired before original restoration")
        current = _FIELDS.get(module)
        if current is None: raise RuntimeError("Basic private controls lost their actual publication receipt")
        expected = {name: reference() for name, reference, _binding, _digest in current}
        for name, reference, binding in _NAMESPACE_COPIES.get(namespace, {}).get(module, ()):
            value = reference()
            if value is None or _tensor_binding(value)[:-1] != binding:
                raise BasicSourceIntegrityError("Basic private counter copy lost its actual admitted destination")
            expected[name] = value
        for name, value in fields:
            actual = module._buffers.get(name)
            if actual is not value and actual is not expected.get(name):
                raise RuntimeError("Basic private field retirement refuses another actor's replacement")
            module._buffers[name] = value
        _FIELDS[module] = original
    _NAMESPACE_RESTORED.add(namespace)


def basic_brain_control_namespace_originals(namespace):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    if namespace not in _NAMESPACE:
        records = []; _NAMESPACE[namespace] = records
        for module, original in tuple(_MODULES.items()):
            owner = original[0]()
            if owner not in namespace.original._children: continue
            _require(module, owner)
            names = tuple(dict.fromkeys((*original[1], *_COUNTER_FIELDS.get(original[2], ()))))
            fields = tuple((name, module._buffers[name]) for name in names)
            states = tuple((value, _tensor_binding(value), owner._digest(value)) for _name, value in fields)
            records.append((weakref.ref(module), weakref.ref(owner), fields, _FIELDS[module], states))
    return tuple(value for _module, _owner, fields, _origin, _states in _NAMESPACE[namespace] for _name, value in fields)


def require_basic_brain_control_namespace(namespace):
    for _module, reference, _fields, _origin, states in _NAMESPACE.get(namespace, ()):
        owner = reference()
        if owner is None: raise RuntimeError("Basic original control anchor retired during private custody")
        for value, binding, digest in states:
            if _tensor_binding(value) != binding or owner._digest(value) != digest:
                raise BasicSourceIntegrityError("Basic private trial changed original control DATA bytes/storage")


def finish_basic_brain_control_namespace(namespace):
    from .basic_training_namespace import BasicTrainingNamespace, _ISSUED
    if type(namespace) is not BasicTrainingNamespace or namespace not in _ISSUED or namespace.phase != "closed":
        raise TypeError("Basic original control beforeimages retire only after actual namespace close ACKs")
    if namespace in _NAMESPACE and namespace not in _NAMESPACE_RESTORED:
        raise RuntimeError("Basic private original control fields have not actually been restored")
    require_basic_brain_control_namespace(namespace)
    _NAMESPACE.pop(namespace, None); _NAMESPACE_COPIES.pop(namespace, None); _NAMESPACE_RESTORED.discard(namespace)


__all__ = ["register_basic_brain_control_roots", "require_basic_brain_control_fields", "basic_rotary_configure", "basic_rotary_ensure",
    "basic_register_tool_route", "basic_register_argument_route", "basic_record_tool_experience", "require_basic_brain_control_quiescence",
    "basic_brain_projection_entry", "basic_brain_control_output_pending", "retire_basic_brain_controls",
    "prepare_basic_brain_control_namespace", "retire_basic_brain_control_namespace", "basic_brain_control_namespace_originals",
    "require_basic_brain_control_namespace", "finish_basic_brain_control_namespace", "require_basic_brain_control_namespace_quiescence",
    "prepare_basic_brain_restore_controls", "register_basic_brain_growth_controls", "retire_basic_brain_growth_controls",
    "retire_basic_brain_growth_namespace_controls"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
