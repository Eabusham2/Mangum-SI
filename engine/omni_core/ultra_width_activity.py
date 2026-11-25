"""Stage retained native activity under a genuine topology writer.

No snapshot/read/bind execution lease is opened inside that writer. Source
cursor objects, histories, event ordinals, times and pending queues remain
canonical; only their coordinate-bearing arrays/pages are separately staged.
The coordinating transaction publishes these dictionary exchanges together
with packed owners and the chronological construction record.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json

import torch

from .ultra_torch_cortex import UltraCorticalCursor, CORTICAL_ROLES
from .ultra_native_cortical_runtime import UltraGenerationActivity, _OwnedReadout
from .ultra_working_continuation import UltraWorkingContinuation
from .ultra_torch_coordination import CorticalScheduleState, _Payload, _Frame
from .working_attention_paging import PagedTensorSequence


class UltraWidthActivityError(ValueError): pass


def mapped_tensor(value, before, after, segments, *, fill=0):
    if (type(value) is not torch.Tensor or value.ndim < 1 or value.shape[-1] != before
            or value.requires_grad or value.grad_fn is not None):
        raise UltraWidthActivityError("native width activity needs its exact detached semantic axis")
    result = torch.full((*value.shape[:-1], after), fill, dtype=value.dtype, device=value.device)
    for old, new, count in segments: result[..., new:new + count].copy_(value[..., old:old + count])
    return result


def _raw_signature(owner):
    # Primitive fingerprints are independent of original mutable containers.
    # The topology caller holds all activity phases and learned owner fences.
    from .ultra_native_cortical_runtime import _tensor_digest
    def tensor(value):
        return id(value), value._version, tuple(value.shape), str(value.dtype), _tensor_digest(value)
    activity = owner.activity
    result = [owner.revision, owner.epoch, owner.recent_spans, id(activity)]
    if activity is None: return tuple(result)
    result.extend((activity._revision, activity.invocation_id, activity.branch_id,
        activity.source_prefix, activity.source_namespace,
        hashlib.sha256(json.dumps(activity.pending, sort_keys=True, separators=(",", ":")).encode()).hexdigest()))
    from .ultra_torch_coordination import schedule_source_digest
    for key, session in activity.sessions.items():
        cursor, history = session.cursor, session.history
        result.append((key, id(session), id(cursor), cursor._signature(), cursor.steps,
            tuple((role, name, tensor(value)) for role, fields in cursor.states.items() for name, value in fields.items()),
            tuple((field, role, tensor(value)) for field in ("spikes", "counts") for role, value in getattr(cursor, field).items()),
            None if cursor._receipt is None else (cursor._receipt[:2], tensor(cursor._receipt[2])),
            schedule_source_digest(cursor), session.frontier, session.exact_ids, session.observation_ids,
            session.internal_cycle, session.cycle_origin, tuple(history.keys.items()),
            tuple(tensor(value.tensor) for value in history.values),
            None if history.sequence is None else (id(history.sequence), tuple(history.sequence.shape),
                tuple(history.sequence.pages), tuple(history.sequence.ends), history.sequence.pager.content_signatures(history.sequence.pages))))
    return tuple(result)


class WidthActivityStage:
    def __init__(self, brain, region_axes, host_axis, *, scopes):
        self.fence(brain, region_axes, host_axis, scopes=scopes)
        self.prepare()

    def fence(self, brain, region_axes, host_axis, *, scopes, _cohort=None):
        """All learned fences must precede this method and its first callback."""
        self.changes, self.staged, self.retired = [], [], []
        self.brain, self.owner = brain, brain.__dict__.get("_ultra_working_continuation")
        self.committed = False
        self.source, self.host_source = None, ()
        self.region_axes = dict(region_axes)
        self.host_axis = host_axis
        marker = "_ultra_complete_host_activity_boundary"
        if brain.__dict__.get(marker) is not None:
            raise UltraWidthActivityError("width activity already has a source publication boundary")
        brain.__dict__[marker] = self
        def unmark():
            if brain.__dict__.get(marker) is self: brain.__dict__.pop(marker)
        scopes.callback(unmark)
        owner = self.owner
        if owner is not None and type(owner) is not UltraWorkingContinuation:
            raise UltraWidthActivityError("width activity has another accepted working owner")
        allowed = None if owner is None else owner.activity
        self.allowed = allowed
        if _cohort is not None:
            if type(_cohort) is not WidthActivityGroup or not _cohort.owns(brain, owner, allowed):
                raise UltraWidthActivityError("width activity cohort has no exact canonical host/accepted ownership")
            allowed_activities = _cohort.activities
            self._host_tensor_cache = _cohort.host_tensor_cache
        else:
            allowed_activities = () if allowed is None else (allowed,)
            self._host_tensor_cache = {}
        for region in region_axes:
            for activity in tuple(region._native_activity_owners):
                if not activity._closed and not any(activity is candidate for candidate in allowed_activities):
                    raise UltraWidthActivityError("width publication awaits an independently owned native invocation; its frontier was retained")
        if owner is not None:
            if type(owner) is not UltraWorkingContinuation or owner.root() is not brain.decoder:
                raise UltraWidthActivityError("width activity has another accepted working owner")
            if owner._requests or owner._completed is not None or owner._retired:
                raise UltraWidthActivityError("width activity awaits its original working publication/cleanup")
            scopes.enter_context(owner._transition("native-width-publication"))
            if allowed is not None:
                if type(allowed) is not UltraGenerationActivity or allowed._trial_readers or allowed._retired:
                    raise UltraWidthActivityError("width activity cannot discard an unfinished private neural trial")
                scopes.enter_context(allowed._transition("native-width-publication"))
                for session in allowed.sessions.values():
                    cursor = session.cursor
                    if type(cursor) is not UltraCorticalCursor or cursor._tapes or session.history.closed or session.history._retired:
                        raise UltraWidthActivityError("width activity requires the actual settled cursor/readout owner")
                    scopes.enter_context(cursor._transition("native-width-publication"))
            self.source = _raw_signature(owner)
        if host_axis is not None:
            before, after, segments, resources = host_axis
            fields = []
            if hasattr(brain, "liquid_state"): fields.append((brain, "liquid_state", brain.liquid_state))
            for name in ("_starter_action_language_cache", "_starter_action_internal_cache"):
                value = getattr(brain, name, None)
                if value is not None: fields.append((brain, name, value))
            for name in ("working_memory",):
                if hasattr(brain, name):
                    if type(getattr(brain, name)) is not list: raise UltraWidthActivityError("hot working activity lost its original list")
                    fields.append((brain, name, getattr(brain, name)))
            lifecycle = getattr(brain, "memory_lifecycle", None)
            if lifecycle is not None: fields.append((lifecycle, "afterimage_vectors", lifecycle.afterimage_vectors))
            from .ultra_native_auxiliary import derived_metadata
            decoder = brain.decoder
            for name in ("last_generation_neural_state", "last_region_activity"):
                value = decoder.__dict__.get(name)
                if value is None or type(value) is tuple and not value: continue
                if not derived_metadata(decoder, name, value):
                    raise UltraWidthActivityError("width publication encountered an unknown latest neural output")
                fields.append((decoder, name, value))
                if name == "last_region_activity" and (_cohort is None or (id(decoder), name) not in _cohort.field_axes):
                    raise UltraWidthActivityError("regional latest readouts lack their exact original parent coordinate axes")
            self.host_fields = tuple(fields)
            self.field_axes = {} if _cohort is None else _cohort.field_axes
            self.host_source = self._host_signature()
        else: self.host_fields = ()
        self._axis_source = self._axis_signature()

    def _axis_signature(self):
        axis = None if self.host_axis is None else (*self.host_axis[:3], id(self.host_axis[3]))
        return (axis, tuple(sorted((id(region), *value) for region, value in self.region_axes.items())),
            tuple(sorted(getattr(self, "field_axes", {}).items())))

    def prepare(self):
        self.validate()
        host_axis = self.host_axis
        if host_axis is not None:
            before, after, segments, resources = host_axis
            self.host_bytes = 0
            for target, name, value in self.host_fields:
                values = value if type(value) in (list, tuple) else (value,)
                axes = self.field_axes.get((id(target), name), ((before, after, segments),) * len(values))
                if len(axes) != len(values):
                    raise UltraWidthActivityError("retained output tuple has another actual parent coordinate closure")
                size = 0
                for item, (old, new, mapping) in zip(values, axes):
                    prior = self._host_tensor_cache.get(id(item))
                    if prior is None: size += item.numel() // old * new * item.element_size()
                    elif prior[0] is not item or prior[1:4] != (old, new, mapping):
                        raise UltraWidthActivityError("shared retained tensor has contradictory actual width coordinates")
                lease = resources.acquire(size + 8192, "Ultra retained widened host activity")
                self.staged.append(lease)
                changed = []
                for item, (old, new, mapping) in zip(values, axes):
                    prior = self._host_tensor_cache.get(id(item))
                    if prior is None:
                        prior = (item, old, new, mapping, mapped_tensor(item, old, new, mapping))
                        self._host_tensor_cache[id(item)] = prior
                    changed.append(prior[4])
                self.change(target.__dict__, name, changed if type(value) is list else tuple(changed) if type(value) is tuple else changed[0])
                # Preserve the charge in the actual native lifetime, not only
                # through a temporary allocation scope.
                self.host_leases = getattr(self, "host_leases", ()) + (lease,)
                self.host_bytes += size + 8192
        if self.allowed is not None:
            for session in self.allowed.sessions.values():
                axis = self.region_axes.get(session.cursor.region)
                if axis is not None: self.cursor(session, *axis)

    def change(self, target, key, value):
        self.changes.append((target, key, key in target, target.get(key), value))

    def _host_signature(self):
        def one(value):
            digest = hashlib.sha256()
            for part in value.detach().reshape(-1).split(8192):
                digest.update(part.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            return id(value), value._version, tuple(value.shape), digest.digest()
        return tuple((id(target), name, id(getattr(target, name)),
            tuple(one(item) for item in getattr(target, name)) if type(getattr(target, name)) in (list, tuple) else one(getattr(target, name)))
            for target, name, _original in getattr(self, "host_fields", ()))

    def cursor(self, session, before, after, segments):
        cursor, region, history = session.cursor, session.cursor.region, session.history
        size = cursor.required_bytes(after, cursor.batch_size, cursor.dtype)
        lease = region.resources.acquire(size, "Ultra widened retained cortical activity and counters")
        self.staged.append(lease)
        states = {role: {name: mapped_tensor(value, before, after, segments, fill=1 if name == "modulation" else 0)
            for name, value in fields.items()} for role, fields in cursor.states.items()}
        spikes = {role: mapped_tensor(value, before, after, segments) for role, value in cursor.spikes.items()}
        counts = {role: mapped_tensor(value, before, after, segments) for role, value in cursor.counts.items()}
        receipt = None if cursor._receipt is None else (*cursor._receipt[:2], mapped_tensor(cursor._receipt[2], before, after, segments))
        for key, value in (("states", states), ("spikes", spikes), ("counts", counts), ("_receipt", receipt),
                ("_lease", lease), ("_epoch", cursor._epoch + 1), ("_revision", cursor._revision + 1), ("_fork_origin", None)):
            self.change(cursor.__dict__, key, value)
        self.retired.append(cursor._lease)
        schedule = self.schedule(cursor, before, after, segments)
        self.change(cursor.__dict__, "_coordination", schedule)
        if cursor._coordination is not None: self.retired.append(_ScheduleRetirement(cursor._coordination))
        if history.sequence is not None:
            source = history.sequence
            target = PagedTensorSequence(source.pager, (*source.shape[:-1], after), source.dtype, source.axis)
            target._page_tokens = source._page_tokens
            self.staged.append(target)
            for identifier, end in zip(source.pages, source.ends):
                with source.pager._state_lock: original_size = source.pager._pages[identifier].size
                scratch = region.resources.acquire(8192 + original_size * 2 + original_size // before * after * 2,
                    "Ultra bounded widened retained readout page transfer")
                self.staged.append(scratch)
                value = source.pager.read_page(identifier)
                changed = mapped_tensor(value, before, after, segments)
                # save_page expects the sequence axis already moved to0.
                # Original sequence boundaries/indices are retained exactly;
                # append() is not allowed to coalesce/repartition this history.
                target.pages.append(source.pager.save_page(changed, retained_context=True))
                target.ends.append(end); target._shape[target.axis] = end
                del value, changed
                scratch.release(); self.staged.remove(scratch)
            self.change(history.__dict__, "sequence", target)
            self.retired.append(source)
        else:
            values = []
            for owned in history.values:
                target = _OwnedReadout(region, mapped_tensor(owned.tensor, before, after, segments), "Ultra widened historical cortical readout")
                self.staged.append(target); values.append(target)
            self.change(history.__dict__, "values", values)
            self.retired.extend(history.values)

    def schedule(self, cursor, before, after, segments):
        source = cursor._coordination
        if source is None: return None
        if type(source) is not CorticalScheduleState or source.references != 1:
            raise UltraWidthActivityError("native pending event queue has another shared active owner")
        region, frames = cursor.region, []
        lease = region.resources.acquire(source.size, "Ultra widened pending-event metadata")
        self.staged.append(lease)
        for frame in source.frames:
            values = frame.payload.values
            size = frame.payload.size + cursor.batch_size * (after - before) * 10 * cursor.states["I"]["activity"].element_size()
            payload_lease = region.resources.acquire(size, "Ultra widened pending native source frame")
            # Payload release is owned independently until the new queue is
            # transferred. Preserve due/remaining/time/mask exactly.
            payload = _Payload(region.control_owner, payload_lease, size, {})
            self.staged.append(_PayloadRetirement(payload))
            payload.values.update({key: mapped_tensor(values[key], before, after, segments) for key in ("inputs", "feedback")},
                time=values["time"].detach().clone(), mask=values["mask"].detach().clone(),
                sources={role: mapped_tensor(value, before, after, segments) for role, value in values["sources"].items()},
                branches=None if values["branches"] is None else tuple(mapped_tensor(value, before, after, segments) for value in values["branches"]),
                best_pick=values["best_pick"])
            frames.append(_Frame(frame.ordinal, payload, {key: value.detach().clone() for key, value in frame.due.items()},
                {key: value.detach().clone() for key, value in frame.remaining.items()}))
        result = CorticalScheduleState(cursor, lease, source.size, source.time.detach().clone(),
            {key: value.detach().clone() for key, value in source.last.items()}, frames,
            deliveries=source.deliveries, concurrency=source.concurrency)
        # New queue owns these exact leases/payloads after the single exchange.
        return result

    def validate(self):
        if (self.brain.__dict__.get("_ultra_working_continuation") is not self.owner
                or self.owner is not None and self.owner.root() is not self.brain.decoder
                or self.brain.__dict__.get("_ultra_complete_host_activity_boundary") is not self
                or self._axis_signature() != self._axis_source):
            raise UltraWidthActivityError("canonical host or accepted activity coordinate custody changed during width admission")
        if self.owner is not None and _raw_signature(self.owner) != self.source:
            raise UltraWidthActivityError("accepted native source changed during width staging")
        if self._host_signature() != self.host_source:
            raise UltraWidthActivityError("host activity changed during width staging")


class WidthActivityGroup:
    """One actual canonical accepted-owner cohort over a connected forest.

    Only exact host fields/root identities supply activities. Independent
    invocation/trial owners remain rejected; a caller list of activity IDs or
    a pre-fenced boolean cannot authorize skipping them.
    """
    def __init__(self, hosts, region_axes, *, scopes, field_axes=None):
        hosts = tuple(hosts)
        if not hosts or len({id(brain) for brain, _domain, _axis in hosts}) != len(hosts):
            raise UltraWidthActivityError("width cohort requires distinct exact canonical host roots")
        self.bindings, self.activities, self.host_tensor_cache = [], (), {}
        self.field_axes = {} if field_axes is None else dict(field_axes)
        self.stages, self._committed = [], False
        for brain, domain, axis in hosts:
            owner = brain.__dict__.get("_ultra_working_continuation")
            if owner is not None and (type(owner) is not UltraWorkingContinuation or owner.root() is not brain.decoder):
                raise UltraWidthActivityError("connected width cohort has a foreign accepted working root")
            activity = None if owner is None else owner.activity
            if owner is not None and any(owner is prior[1] for prior in self.bindings):
                raise UltraWidthActivityError("connected hosts cannot alias one accepted working owner")
            if activity is not None:
                if type(activity) is not UltraGenerationActivity or any(activity is prior for prior in self.activities):
                    raise UltraWidthActivityError("connected hosts cannot alias one accepted native activity")
                self.activities += (activity,)
            self.bindings.append((brain, owner, activity, domain, axis))
        for brain, _owner, _activity, _domain, axis in self.bindings:
            stage = WidthActivityStage.__new__(WidthActivityStage)
            stage.fence(brain, region_axes, axis, scopes=scopes, _cohort=self)
            self.stages.append(stage)

    def owns(self, brain, owner, activity):
        return any(brain is original and owner is canonical and activity is accepted
            for original, canonical, accepted, _domain, _axis in self.bindings)

    @property
    def changes(self): return [item for stage in self.stages for item in stage.changes]
    @property
    def staged(self): return [item for stage in self.stages for item in stage.staged]
    @property
    def retired(self): return [item for stage in self.stages for item in stage.retired]
    @property
    def host_retention(self):
        return tuple((binding[3], getattr(stage, "host_leases", ()), getattr(stage, "host_bytes", 0))
            for binding, stage in zip(self.bindings, self.stages) if getattr(stage, "host_leases", ()))
    @property
    def committed(self): return self._committed
    @committed.setter
    def committed(self, value):
        self._committed = value
        for stage in self.stages: stage.committed = value

    def prepare(self):
        for stage in self.stages: stage.prepare()

    def validate(self):
        for stage in self.stages: stage.validate()


class _ScheduleRetirement:
    def __init__(self, value): self.value = value
    def release(self):
        if self.value is not None:
            value, self.value = self.value, None
            value._release(committed=True)


class _PayloadRetirement:
    def __init__(self, value): self.value = value
    def release(self):
        if self.value is not None:
            value, self.value = self.value, None
            value.release()


__all__ = ["WidthActivityStage", "WidthActivityGroup", "UltraWidthActivityError", "mapped_tensor"]
