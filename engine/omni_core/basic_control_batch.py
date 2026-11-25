"""Tool-control DATA in the SAME original Basic Root beforeimage.

Immutable route/features/event buffers keep their original actual references;
mutable I64 counters use the existing snapshot U8 RAM/disk beforeimage path.
No enrollment occurs before capture and no later control state is called S0.
The real Root restoration actor alone may restore pointers/bytes/field seals.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import threading
import weakref

import torch
from torch.autograd.graph import increment_version

from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _tensor_binding


_KEY = object()
_BATCHES, _CUSTODY = weakref.WeakSet(), set()
_ORIGINS, _PUBLICATIONS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_COUNTERS = ContextVar("omni_actual_basic_control_counters", default=None)
_MUTABLE = {"tool": ("training_steps", "internal_training_steps", "experience_updates"),
    "argument": ("training_steps", "grounded_steps", "grounded_route_updates")}


def _record(module, fields, owner):
    return tuple((name, weakref.ref(module._buffers[name]), _tensor_binding(module._buffers[name]),
        owner._digest(module._buffers[name])) for name in fields)


def _matches(module, record, owner, *, bytes=True):
    for name, reference, binding, digest in record:
        value = module._buffers.get(name)
        if value is not reference() or value is None or _tensor_binding(value) != binding:
            raise BasicSourceIntegrityError("Basic control changed its actual current buffer/header frontier")
        if bytes and owner._digest(value) != digest:
            raise BasicSourceIntegrityError("Basic control bytes changed outside their actual publisher/counter source")


def require_basic_control_batch(value):
    if type(value) is not BasicControlBatch or value not in _BATCHES:
        raise TypeError("Basic control updates require the actual original snapshot participant")
    return value.require()


def prepare_basic_control_batch(snapshot):
    from .basic_native_factory import _COMPONENT_ORIGINS
    if _COMPONENT_ORIGINS.get(snapshot.domain, (None,))[0] != "brain-v1": return None
    return BasicControlBatch(_KEY, snapshot)


def _for_module(module):
    from . import basic_brain_controls as C
    binding = C._binding(module)
    if binding is None: return None
    domain, _owner, original = binding
    if original[2] not in _MUTABLE: return None
    snapshot = domain._batch_snapshot
    batch = None if snapshot is None else snapshot._controls
    if batch is None: raise RuntimeError("Basic structural controls require Root capture before enrollment")
    require_basic_control_batch(batch)
    if module not in batch.expected: raise TypeError("Basic control module is outside its actual captured Root")
    return batch


def retain_basic_control_publication(frame):
    """Called by the real existing publisher BEFORE its first admission."""
    from . import basic_brain_controls as C
    if type(frame) is not C._Publication or frame not in C._CUSTODY or C._ACTIVE.get() is not frame:
        raise TypeError("Basic control enrollment needs its actual original publisher")
    if frame.domain._learning_step is None: return None
    batch = _for_module(frame.module)
    if batch is None: return None
    batch.require_learning()
    if frame.domain is not batch.domain or frame.field_origin is not C._FIELDS.get(frame.module):
        raise BasicSourceIntegrityError("Basic control publisher lost its exact captured field source")
    if _COUNTERS.get() is not None: raise RuntimeError("Basic control publication cannot nest a counter mutation")
    _PUBLICATIONS[frame] = (batch, weakref.ref(frame.module), frame.field_origin,
        batch.snapshot.source_token, batch.expected[frame.module])
    batch.pending.append(frame)
    return batch


@contextmanager
def control_publication_callback(frame):
    """Fence all captured fields/counters at the real publisher admission."""
    original = _PUBLICATIONS.get(frame)
    if original is None:
        yield
        return
    from . import basic_brain_controls as C
    batch, reference, _before, token, _recorded = original
    if (type(frame) is not C._Publication or C._ACTIVE.get() is not frame or frame.module is not reference()
            or frame.domain is not batch.domain or token is not batch.snapshot.source_token
            or frame not in batch.pending):
        raise BasicSourceIntegrityError("Basic control callback lost its actual preissued publisher")
    batch.require_learning()
    step = batch.step
    step._admitting = True
    try:
        with batch.callback():
            yield
    finally: step._admitting = False


def finish_basic_control_publication(frame):
    """Only the actual publisher finish RETURN advances the current frontier."""
    original = _PUBLICATIONS.get(frame)
    if original is None: return
    from . import basic_brain_controls as C
    batch, reference, before, token, recorded = original
    if (type(frame) is not C._Publication or C._ACTIVE.get() is not frame or frame.module is not reference()
            or frame.domain is not batch.domain or token is not batch.snapshot.source_token
            or frame not in batch.pending):
        raise BasicSourceIntegrityError("Basic control publisher has no exact completed original finish")
    C.require_basic_control_publication_finished(frame)
    current = C._FIELDS.get(frame.module)
    if current is not before and (frame.new_origin is None or current is not frame.new_origin):
        raise BasicSourceIntegrityError("Basic control publication replaced its actual private field record")
    # The publisher may replace only its declared structural fields. Fixed
    # I64 counters are never adopted from a quota callback's current bytes.
    _matches(frame.module, tuple(entry for entry in recorded if entry[0] not in frame.original[1]), batch.owner)
    C._require(frame.module, frame.owner)
    batch.expected[frame.module] = _record(frame.module, batch.fields[frame.module], frame.owner)
    batch.field_frontier[frame.module] = current
    batch.pending.remove(frame); _PUBLICATIONS.pop(frame, None)


@contextmanager
def basic_control_counters(module):
    """Existing head counters only, after genuine learning; no new Root fate."""
    batch = _for_module(module)
    if batch is None: raise TypeError("Basic counter updates require an actual captured tool/argument head")
    batch.require_learning()
    if _COUNTERS.get() is not None or batch.pending: raise RuntimeError("Basic counter mutation cannot reenter a publisher")
    before = batch.expected[module]
    mutable = batch.mutable[module]
    token = _COUNTERS.set((batch, module))
    try: yield
    finally:
        try:
            # Only these original I64 counter destinations may move. A failed
            # trusted body still has a known current frontier, while immutable
            # S0 and its actual Root restore authority remain unchanged.
            for name, reference, binding, digest in before:
                value = module._buffers.get(name)
                if name in mutable:
                    if (value is not reference() or value.dtype != torch.int64 or _tensor_binding(value)[:-1] != binding[:-1]
                            or bool((value < 0).any())):
                        raise BasicSourceIntegrityError("Basic counter mutation changed its original I64 destination")
                elif value is not reference() or _tensor_binding(value) != binding or batch.owner._digest(value) != digest:
                    raise BasicSourceIntegrityError("Basic counter mutation changed an immutable structural control")
            batch.expected[module] = _record(module, batch.fields[module], batch.owner)
        except BaseException:
            batch.step.mark_failed()
            raise
        finally: _COUNTERS.reset(token)


class BasicControlBatch:
    def __init__(self, key, snapshot):
        if key is not _KEY: raise TypeError("Basic control batches have no caller/JSON constructor")
        from .basic_batch_snapshot import require_basic_batch_snapshot
        from . import basic_brain_controls as C
        require_basic_batch_snapshot(snapshot, snapshot.domain)
        self.snapshot, self.domain, self.thread = snapshot, snapshot.domain, threading.get_ident()
        self.owner = next(iter(snapshot.domain._owners.values()))
        self.originals, self.fields, self.mutable = {}, {}, {}
        self.expected, self.field_frontier, self.pending = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), []
        self.current_owners = tuple(snapshot.domain._owners.items())
        self.closed, self._callback_depth, self._restoring_actor = False, 0, None
        self.images, self.byte_count = (), 0
        images = []
        _BATCHES.add(self); _CUSTODY.add(self); snapshot._controls = self
        _ORIGINS[self] = weakref.ref(snapshot), weakref.ref(snapshot.domain), snapshot.source_token, weakref.ref(self.owner), self.thread
        for module, original in tuple(C._MODULES.items()):
            if original[0]() not in snapshot.domain._children or original[2] not in _MUTABLE: continue
            C._require(module, original[0]())
            names = tuple(dict.fromkeys((*original[1], *_MUTABLE[original[2]])))
            mutable = tuple(name for name in names if name in _MUTABLE[original[2]])
            record = _record(module, names, self.owner)
            values = tuple((name, module._buffers[name]) for name in names)
            self.originals[weakref.ref(module)] = original, names, mutable, values, C._FIELDS[module], record
            self.fields[module], self.mutable[module] = names, mutable
            self.expected[module], self.field_frontier[module] = record, C._FIELDS[module]
            for name in mutable:
                value = module._buffers[name]
                if value.dtype != torch.int64: raise TypeError("Basic mutable head controls must be actual I64 counters")
                alias = value.detach().reshape(-1).view(torch.uint8)
                key = original[3] + ":" + name
                images.append((self.owner, key, value, alias, _tensor_binding(alias), self.owner._digest(alias)))
        self.images = tuple(images); self.byte_count = sum(alias.numel() for _o, _k, _v, alias, _b, _d in self.images)

    @property
    def step(self): return self.snapshot._step

    def require(self, *, verify_bytes=False):
        from .basic_batch_snapshot import require_basic_batch_snapshot
        from . import basic_brain_controls as C
        origin = _ORIGINS.get(self)
        require_basic_batch_snapshot(self.snapshot, self.domain)
        if (self not in _BATCHES or origin is None or self.closed or self.snapshot is not origin[0]()
                or self.domain is not origin[1]() or self.snapshot.source_token is not origin[2]
                or self.owner is not origin[3]() or threading.get_ident() != origin[4] or self.snapshot._controls is not self):
            raise BasicSourceIntegrityError("Basic controls lost the actual original snapshot/source issuer")
        if verify_bytes:
            if self._restoring_actor is not None:
                self._require_restoring_controls()
            else:
                for module, record in tuple(self.expected.items()):
                    if C._FIELDS.get(module) is not self.field_frontier[module]:
                        raise BasicSourceIntegrityError("Basic control field receipt changed outside its publisher")
                    _matches(module, record, self.owner)
        return self

    def require_learning(self):
        from .basic_learning import _ACTIVE, require_basic_learning_step
        self.require(verify_bytes=True)
        step = require_basic_learning_step(self.step)
        if (_ACTIVE.get() is not step or step.snapshot is not self.snapshot or step.phase != "collecting"
                or step._admitting or step._closing or step._failed or self._callback_depth):
            raise RuntimeError("Basic structural control update needs its actual collecting Root phase")
        if self._restoring_actor is not None:
            raise RuntimeError("Basic control OLD restoration cannot issue a new learning source")
        return self

    def require_cleanup_current(self, *, verify_bytes=False):
        from .basic_batch_snapshot import _SNAPSHOTS
        origin = _ORIGINS.get(self)
        if (self not in _BATCHES or origin is None or self.snapshot is not origin[0]() or self.domain is not origin[1]()
                or self.snapshot.source_token is not origin[2] or self.owner is not origin[3]()
                or not self.closed or self.snapshot not in _SNAPSHOTS
                or self.snapshot._controls is not self or self.snapshot.domain is not self.domain
                or self.snapshot.phase != "closing" or self.snapshot._fate not in ("accepted", "aborted")
                or self.domain._batch_snapshot is not self.snapshot or threading.get_ident() != self.thread):
            raise RuntimeError("Basic control cleanup lacks its exact known Root fate")
        if verify_bytes:
            for module, record in tuple(self.expected.items()): _matches(module, record, self.owner)
        return self

    @contextmanager
    def callback(self):
        self.require(verify_bytes=True)
        if _COUNTERS.get() is not None: raise RuntimeError("Basic counter mutation cannot enter a quota callback")
        values = tuple(reference() for record in self.expected.values() for _n, reference, _b, _d in record)
        fence = _Fence(values); fence.enter(); self._callback_depth += 1
        try:
            yield
        finally:
            try: self.require(verify_bytes=True)
            finally: self._callback_depth -= 1; fence.close()

    def image_entries(self): return tuple((owner, key, alias, digest) for owner, key, _v, alias, _b, digest in self.images)
    def current_inventory(self): return self.current_owners
    def add_ram_images(self):
        for owner, key, _v, alias, _b, digest in self.images:
            copied = alias.clone()
            if owner._digest(copied) != digest: raise BasicSourceIntegrityError("Basic counter S0 copy changed original bytes")
            self.snapshot._before[owner] += ((key, copied),)
    def disk_tensors(self): return {"controls." + key: alias for _o, key, _v, alias, _b, _d in self.images}
    def saved_activity(self): return {}  # Already in the actual saved Root core role.
    def require_original(self, step):
        if step is not self.step or step.source_token is not self.snapshot.source_token:
            raise BasicSourceIntegrityError("Basic controls borrowed another actual causal Step")
        self.snapshot._require_prefix_frontier()
    def is_original(self):
        if self.pending: return False
        try:
            from . import basic_brain_controls as C
            for reference, (_module_origin, _names, _mutable, values, field_origin, record) in self.originals.items():
                module = reference()
                if module is None or C._FIELDS.get(module) is not field_origin: return False
                for name, value in values:
                    if module._buffers.get(name) is not value: return False
                _matches(module, record, self.owner)
            return True
        except BasicSourceIntegrityError: return False
    def verify_outer_head(self, head):
        self.require(verify_bytes=True); self.snapshot._require_prefix_frontier()
        if head is not self.snapshot._local_head or head is not self.domain._learning_head or head[0] <= self.snapshot._before_head[0]:
            raise BasicSourceIntegrityError("Basic controls disagree with their actual saved Root frontier")
        return True

    def _restore_actor(self, actor):
        from .basic_batch_snapshot import _RESTORES
        if (actor not in _RESTORES or actor.source is not self.snapshot or self.snapshot._restoration is not actor
                or self.snapshot._fate is not None or self.snapshot.phase != "restoring"):
            raise TypeError("Basic controls restore only through the SAME actual Root OLD actor")

    def _require_restoring_controls(self):
        from . import basic_brain_controls as C
        self._restore_actor(self._restoring_actor)
        for reference, (_origin, _names, mutable, values, field_origin, recorded) in self.originals.items():
            module = reference()
            if module is None or C._FIELDS.get(module) is not field_origin:
                raise BasicSourceIntegrityError("Basic control OLD lost its original structural field source")
            for name, value in values:
                if module._buffers.get(name) is not value:
                    raise BasicSourceIntegrityError("Basic control OLD has a foreign original destination")
            for name, tensor, binding, digest in recorded:
                value = tensor()
                if value is None or _tensor_binding(value)[:-1] != binding[:-1]:
                    raise BasicSourceIntegrityError("Basic control OLD changed its original destination extent")
                if name not in mutable and (_tensor_binding(value) != binding or self.owner._digest(value) != digest):
                    raise BasicSourceIntegrityError("Basic control OLD changed immutable original bytes")

    def abort_partial_appends(self, actor):
        self._restore_actor(actor)
        if self._restoring_actor is not None and self._restoring_actor is not actor:
            raise BasicSourceIntegrityError("Basic control OLD cannot replace its original restoration actor")
        for frame in tuple(reversed(self.pending)):
            frame.finish()
            # The existing publisher itself restores an unreturned partial
            # pointer pair, or leaves its actual completed new-origin record.
            from . import basic_brain_controls as C
            C.require_basic_control_publication_finished(frame)
            current = C._FIELDS.get(frame.module)
            before = _PUBLICATIONS[frame][2]
            if current is not before and current is not frame.new_origin:
                raise BasicSourceIntegrityError("Basic partial publisher has a foreign field record")
            self.pending.remove(frame); _PUBLICATIONS.pop(frame, None)
        # Only this actual SAME Root OLD actor may withdraw learned-after
        # structure. Mutable destinations are copied from immutable S0 later;
        # their current contents are never relabeled as a new beforeimage.
        from . import basic_brain_controls as C
        for reference, (_origin, _names, _mutable, values, field_origin, _before) in self.originals.items():
            module = reference()
            if module is None: raise BasicSourceIntegrityError("Basic original control retired before Root OLD")
            for name, value in values: module._buffers[name] = value
            C._FIELDS[module] = field_origin
        self._restoring_actor = actor
        self._require_restoring_controls()

    def restore_activity(self, reader):
        from . import basic_brain_controls as C
        actor, source = self.snapshot._restoration, self.snapshot
        self._restore_actor(actor)
        if self._restoring_actor is not actor:
            raise BasicSourceIntegrityError("Basic control OLD lacks its original pointer withdrawal")
        self._require_restoring_controls()
        for owner, key, _value, target, _binding, digest in self.images:
            actor.target = owner, key, target, _tensor_binding(target), digest
            if reader is None:
                before = dict(source._before[owner])[key]
                chunks = ((start, bytes(owner._read_bytes(before, start, min(65536, before.numel() - start))))
                    for start in range(0, before.numel(), 65536))
            else:
                spec = reader.specs["controls." + key]
                if spec.dtype != torch.uint8 or spec.shape != tuple(target.shape):
                    raise BasicSourceIntegrityError("Basic control S0 disk extent changed")
                def disk_chunks(spec=spec):
                    source._file.seek(spec.offset)
                    for start in range(0, spec.byte_count, 65536):
                        count = min(65536, spec.byte_count - start)
                        if source._file.readinto(memoryview(source._window)[:count]) != count:
                            raise BasicSourceIntegrityError("Basic counter beforeimage is truncated")
                        yield start, bytes(memoryview(source._window)[:count])
                chunks = disk_chunks()
            for start, block in chunks: ctypes.memmove(target.data_ptr() + start, block, len(block))
            if owner._digest(target) != digest: raise BasicSourceIntegrityError("Basic counter OLD failed exact readback")
            increment_version(target); actor.target = None
        self.expected.clear(); self.field_frontier.clear()
        for reference, (_origin, names, _mutable, _values, field_origin, _before) in self.originals.items():
            module = reference()
            self.expected[module] = _record(module, names, self.owner)
            self.field_frontier[module] = field_origin

    def note_restored_activity(self, owner, key, target, digest):
        entry = next((value for value in self.images if value[0] is owner and value[1] == key), None)
        if entry is None: return False
        if target is not entry[3] or owner._digest(target) != digest:
            raise BasicSourceIntegrityError("Basic interrupted counter restore changed its actual target")
        return True
    def restore_appended(self, actor): self._restore_actor(actor)
    def finish_restore(self, actor):
        self._restore_actor(actor)
        if self.pending: raise BasicOwnerCleanupPending(self, RuntimeError("Basic control publisher cleanup remains pending"))
        for module, record in tuple(self.expected.items()): _matches(module, record, self.owner)
        self._restoring_actor = None
    def close(self):
        if self.closed: return
        if self.snapshot._fate not in ("accepted", "aborted") or self.pending:
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic controls await actual Root fate/publisher cleanup"))
        self.images = (); self.originals.clear(); self.fields.clear(); self.mutable.clear()
        self.closed = True; _CUSTODY.discard(self)


__all__ = ["prepare_basic_control_batch", "require_basic_control_batch", "retain_basic_control_publication",
    "finish_basic_control_publication", "control_publication_callback", "basic_control_counters"]
