"""Owned event-driven scheduling of the actual native six-role circuit.

No reference cortex, second model, semantic expert labels or float masters are
made here. Every target reads one immutable prior source boundary through its
existing packed projection owners. Exact clipped-linear learned gates can be
zero: that role does not project or run its cell, and its input remains queued.

Learned logical delays deliver one event fraction across receiving boundaries;
they never sleep. Receiving loss gradients follow the retained real source
activity and these fractions, including earlier tokens. A consumed fraction is
not offered twice. Gates scale the admitted signal, not its acknowledgment.
Numerical derivatives are exact away from the explicitly piecewise boundaries.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import math
import struct
import threading

import torch

from .acceleration import acceleration_enabled, acceleration_scope
from .ultra_cortex import CORTICAL_ROLES
from .ultra_temporal import UltraTemporalPause
from .ultra_coordination_layout import COORDINATION_RANGES, INITIAL_CODES


FORMAT = "omni-ultra-native-role-schedule"
VERSION = 1
_WORKER_STACK_BYTES = 8 * 1024 * 1024


def _retire(controls, lease, payload=None, size=0, *, committed=False):
    controls.retire(lease, payload, size, committed=committed)


class _Payload:
    """Immutable native source tensors, pinned by independent schedule roots."""
    def __init__(self, controls, lease, size, values):
        self.controls, self.lease, self.size, self.values = controls, lease, size, values
        self._lock, self.references = threading.Lock(), 1

    def pin(self):
        with self._lock:
            if self.references < 1:
                raise RuntimeError("native source frame has retired")
            self.references += 1
        return self

    def release(self):
        with self._lock:
            if self.references < 1:
                raise RuntimeError("native source frame pin was released twice")
            self.references -= 1
            if self.references:
                return
            lease, values, self.lease, self.values = self.lease, self.values, None, None
        # Publish retirement ownership before invoking the quota callback.
        _retire(self.controls, lease, values, self.size, committed=True)

    def detached_view(self):
        values = self.values
        copied = {name: values[name].detach() for name in ("inputs", "feedback", "time", "mask")}
        copied.update(sources={key: value.detach() for key, value in values["sources"].items()},
            branches=None if values["branches"] is None else tuple(value.detach() for value in values["branches"]),
            best_pick=values["best_pick"])
        return _Payload(self.controls, _PayloadPinsRetirement((self.pin(),)), self.size, copied)


@dataclass(frozen=True)
class _Frame:
    ordinal: int
    payload: _Payload
    due: dict
    remaining: dict


class _RootRetirement:
    def __init__(self, root):
        self.root, self.payloads, self.lease = root, [frame.payload for frame in root.frames], root.lease

    def release(self):
        # Each successful pin release is removed before another callback can
        # fail; retry cannot decrement the same immutable source pin twice.
        while self.payloads:
            payload = self.payloads.pop()
            payload.release()
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        self.root = None


class _PayloadPinsRetirement:
    def __init__(self, payloads): self.payloads = list(payloads)

    def release(self):
        while self.payloads:
            self.payloads.pop().release()


class CorticalScheduleState:
    """An immutable, independently retained cursor activity root, not authority."""
    def __init__(self, cursor, lease, size, time, last, frames, *, deliveries=None, concurrency=0):
        self.controls, self.lease, self.size = cursor.region.control_owner, lease, size
        self.time, self.last, self.frames = time, last, tuple(frames)
        self.deliveries = deliveries or {role: (0,) * cursor.batch_size for role in CORTICAL_ROLES}
        self.concurrency = concurrency
        self._lock, self.references = threading.Lock(), 1

    @staticmethod
    def metadata_bytes(batch, frames, element):
        return 8192 + batch * (7 * element + 48) + frames * (8192 + 12 * batch * element)

    @staticmethod
    def payload_bytes(cursor, branches):
        element = cursor.states["I"]["activity"].element_size()
        return 4096 + cursor.batch_size * (cursor.region.width * (10 if branches else 8) * element + element + 1)

    def _pin(self):
        with self._lock:
            if self.references < 1:
                raise RuntimeError("native role schedule has retired")
            self.references += 1
        return self

    def _release(self, *, committed=False):
        with self._lock:
            if self.references < 1:
                raise RuntimeError("native role schedule pin was released twice")
            self.references -= 1
            if self.references:
                return
            retirement = _RootRetirement(self)
        _retire(self.controls, retirement, size=self.size, committed=committed)

    def _fork_detached(self, cursor):
        # Independent Tensor views sever the parent's autograd graph while
        # retaining its actual immutable data pins. A read-only probe must not
        # credit an original learning wave through queued source tensors.
        size = self.size + 4096 * len(self.frames)
        lease = cursor.region.resources.acquire(size, "Ultra native role probe queue COW metadata")
        frames = []
        try:
            for frame in self.frames:
                payload = frame.payload.detached_view()
                frames.append(_Frame(frame.ordinal, payload,
                    {key: value.detach() for key, value in frame.due.items()},
                    {key: value.detach() for key, value in frame.remaining.items()}))
            return CorticalScheduleState(cursor, lease, size, self.time.detach(),
                {key: value.detach() for key, value in self.last.items()}, frames,
                deliveries=self.deliveries, concurrency=self.concurrency)
        except BaseException:
            with self.controls._lock:
                self.controls._queue(_PayloadPinsRetirement([frame.payload for frame in frames]))
                self.controls._queue(lease, size=size)
            self.controls.retire(None, committed=False)
            raise

    def _detached(self):
        # Only Tensor views change; the same immutable source storage/leases
        # remain retained. No complete input or learned weight is copied.
        for frame in self.frames:
            values = frame.payload.values
            if values is not None:
                for field in ("inputs", "feedback", "time"):
                    values[field] = values[field].detach()
                values["sources"] = {key: value.detach() for key, value in values["sources"].items()}
                if values["branches"] is not None:
                    values["branches"] = tuple(value.detach() for value in values["branches"])
        self.time = self.time.detach()
        self.last = {key: value.detach() for key, value in self.last.items()}
        self.frames = tuple(_Frame(frame.ordinal, frame.payload,
            {key: value.detach() for key, value in frame.due.items()},
            {key: value.detach() for key, value in frame.remaining.items()}) for frame in self.frames)


def _coordinate(region, role, name, learning, dtype, device):
    from .ultra_torch_cortex import _ControlTile, _CONTROL_TILE
    trigger = region.control_owner._autograd_trigger
    if learning is None:
        trigger = trigger.detach()
    parts = []
    for start in range(0, region.width, _CONTROL_TILE):
        parts.append(_ControlTile.apply(trigger, region.control_owner, learning, role, name,
            start, min(_CONTROL_TILE, region.width - start), dtype, device))
    return torch.cat(parts)


def _delay(region, role, learning, inputs):
    code = _coordinate(region, role, "transmission_delay", learning, inputs.dtype, inputs.device)
    return (13. * code + 13.).mean().expand(inputs.shape[0], 1)


def _gate(region, role, learning, inputs, feedback, activity, pending):
    def code(name):
        return _coordinate(region, role, name, learning, inputs.dtype, inputs.device)
    # All are actual bounded activity features, not semantic region presets.
    logit = (code("gate_bias") + code("gate_input") * inputs.tanh() +
        code("gate_feedback") * feedback.tanh() + code("gate_state") * activity +
        code("gate_pending") * pending.tanh()).mean(dim=1, keepdim=True)
    return ((logit + 1.) * .5).clamp(0., 1.)


def _active_indices(active, resources):
    if active.device.type == "cpu":
        return torch.nonzero(active, as_tuple=False).flatten()
    from .ultra_device_activity import require_device_activity
    scope = require_device_activity(resources)
    if active.dtype != torch.bool or active.ndim != 1:
        raise ValueError("native role scheduler needs its one-dimensional Boolean mask")
    # Only receiving-role ID metadata crosses CPU here. All neural projections,
    # gates, delayed activity and cell arithmetic stay on the actual device.
    lease = resources.acquire(8192 + active.numel() * 32, "Ultra bounded receiving-role ID metadata")
    try:
        indices = []
        for start in range(0, active.numel(), 8192):
            flags = active[start:start + 8192].detach().cpu().tolist()
            indices.extend(start + offset for offset, enabled in enumerate(flags) if enabled)
        source = torch.tensor(indices, dtype=torch.int64, device="cpu")
        return scope.allocator.from_cpu(source, device=active.device, purpose="Ultra receiving-role ID upload")
    finally: lease.release()


def transition(region, cursor, inputs, feedback, mask, delta, token_index, branches, learning, *, cell, project, best_pick=False):
    """Stage ALL selected native work before the caller publishes one cursor."""
    old = cursor._coordination
    element, batch, width = inputs.element_size(), cursor.batch_size, region.width
    old_frames = () if old is None else old.frames
    size = CorticalScheduleState.metadata_bytes(batch, len(old_frames) + 1, element)
    lease = region.resources.acquire(size, "Ultra native role event queue candidate")
    result, payload = None, None
    pinned = []
    try:
        payload_size = CorticalScheduleState.payload_bytes(cursor, branches is not None)
        payload_lease = region.resources.acquire(payload_size, "Ultra native timestamped source activity")
        values = {}
        payload = _Payload(region.control_owner, payload_lease, payload_size, values)
        zero = inputs.new_zeros((batch, 1))
        before = zero if old is None else old.time
        time = before + mask.unsqueeze(1).to(inputs.dtype) * delta
        if not bool(torch.isfinite(time).all().item()) or (bool((time[mask] <= before[mask]).any().item())
                if inputs.device.type == "cpu" else bool((mask.unsqueeze(1) & (time <= before)).any().item())):
            raise ValueError("native cortical logical clock cannot represent its admitted interval")
        values.update(inputs=inputs.clone(), feedback=feedback.clone(), time=time.clone(), mask=mask.clone(),
            sources={role: cursor.states[role]["activity"].clone() for role in CORTICAL_ROLES},
            branches=None if branches is None else tuple(value.clone() for value in branches), best_pick=best_pick)
        due = {role: time + _delay(region, role, learning, inputs) for role in CORTICAL_ROLES}
        remaining = {role: mask.unsqueeze(1).to(inputs.dtype) for role in CORTICAL_ROLES}
        for frame in old_frames:
            pinned.append(frame.payload.pin())
        frames = [*old_frames, _Frame(token_index, payload, due, remaining)]
        pinned.append(payload)
        last = {role: zero if old is None else old.last[role] for role in CORTICAL_ROLES}
        pending = sum((frame.payload.values["inputs"] * frame.remaining["IV"] for frame in frames), torch.zeros_like(inputs))
        gates = {role: _gate(region, role, learning, inputs, feedback,
            cursor.states[role]["activity"], pending) for role in CORTICAL_ROLES}
        offers, selected = {}, []
        for role in CORTICAL_ROLES:
            parts = []
            for frame in frames:
                offered = (time - frame.due[role] + 1.).clamp(0., 1.)
                already = 1. - frame.remaining[role]
                part = (offered - already).clamp_min(0.)
                part = torch.where(offered == 1., frame.remaining[role], part)
                part = torch.where(mask.unsqueeze(1) & (gates[role] > 0), part, torch.zeros_like(part))
                if role == "I" and frame.payload.values["best_pick"] and not best_pick:
                    part = torch.zeros_like(part)
                parts.append(part)
            offers[role] = tuple(parts)
            if any(bool((part > 0).any().item()) for part in parts):
                selected.append(role)

        def execute(role):
            parts = offers[role]
            active = torch.stack(parts).sum(dim=0).squeeze(1) > 0
            indices = _active_indices(active, region.resources)
            if not len(indices):
                raise RuntimeError("coordinator selected a role with no admitted receiving event")
            current = inputs.new_zeros((len(indices), width))
            scale = 1. / math.sqrt(6 * width)
            for source in CORTICAL_ROLES:
                source_values = sum((frame.payload.values["sources"][source] * part
                    for frame, part in zip(frames, parts)), torch.zeros_like(inputs))
                current = current + scale * project(source, role, source_values.index_select(0, indices))
            if role in ("IV", "I"):
                field = "inputs" if role == "IV" else "feedback"
                incoming = sum((frame.payload.values[field] * part for frame, part in zip(frames, parts)), torch.zeros_like(inputs))
                current = current + incoming.index_select(0, indices)
            current = current * gates[role].index_select(0, indices)
            branch_values = None
            if role == "I" and best_pick:
                branch_values = tuple(sum(((frame.payload.values["branches"][i] if frame.payload.values["branches"] is not None
                    else torch.zeros_like(inputs)) * part for frame, part in zip(frames, parts)),
                    torch.zeros_like(inputs)).index_select(0, indices) for i in range(2))
                if all(frame.payload.values["branches"] is None for frame in frames):
                    branch_values = (current, current)
            state = {name: value.index_select(0, indices) for name, value in cursor.states[role].items()}
            elapsed = (time - last[role]).index_select(0, indices)
            candidate, emitted = cell(region, role, current, state, elapsed, branches=branch_values, learning=learning)
            next_state = {name: cursor.states[role][name].index_copy(0, indices, value) for name, value in candidate.items()}
            next_spikes = cursor.spikes[role].index_copy(0, indices, emitted)
            next_counts = cursor.counts[role].index_add(0, indices, emitted)
            if bool((next_counts < cursor.counts[role]).any().item()):
                raise OverflowError("native cortical event counter overflowed")
            return next_state, next_spikes, next_counts, torch.where(active.unsqueeze(1), time, last[role])

        # Off and a refused stack reservation change scheduling only: all
        # selected roles read the same source and keep their reduction order.
        accelerated = acceleration_enabled()
        workers = (min(region.coordination_workers, len(selected))
                   if accelerated and not torch.is_grad_enabled() and learning is None else 1)
        worker_lease = None
        if workers > 1:
            try:
                worker_lease = region.resources.acquire(workers * _WORKER_STACK_BYTES,
                    "Ultra admitted concurrent native role workers")
            except UltraTemporalPause:
                workers = 1
            except Exception as error:
                from .offload import NeuralStateResourcePause
                if not isinstance(error, NeuralStateResourcePause):
                    raise
                workers = 1
        try:
            if workers > 1:
                from .ultra_device_activity import current_device_activity
                activity_scope = current_device_activity()
                def run(role):
                    # Executor threads start with their own policy context.
                    # Use this request's choice, like the device activity scope.
                    with acceleration_scope(accelerated), \
                            (nullcontext() if activity_scope is None else activity_scope.for_thread()), torch.no_grad():
                        return execute(role)
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ultra-native-role") as executor:
                    futures = [executor.submit(run, role) for role in selected]
                    outputs = {role: future.result() for role, future in zip(selected, futures)}
            else:
                outputs = {role: execute(role) for role in selected}
        finally:
            if worker_lease is not None:
                _retire(region.control_owner, worker_lease, size=workers * _WORKER_STACK_BYTES)
        states, spikes, counts = dict(cursor.states), dict(cursor.spikes), dict(cursor.counts)
        deliveries = {role: list((0,) * batch if old is None else old.deliveries[role]) for role in CORTICAL_ROLES}
        for role, (state, emitted, total, updated) in outputs.items():
            states[role], spikes[role], counts[role], last[role] = state, emitted, total, updated
        retained = []
        for index, frame in enumerate(frames):
            remainder = {role: (frame.remaining[role] - offers[role][index]).clamp(0., 1.) for role in CORTICAL_ROLES}
            for role in CORTICAL_ROLES:
                finished = (frame.remaining[role] > 0) & (remainder[role] == 0)
                for row, done in enumerate(finished.detach().cpu().flatten().tolist()):
                    deliveries[role][row] += int(done)
            if any(bool(value.any().item()) for value in remainder.values()):
                retained.append(_Frame(frame.ordinal, frame.payload, frame.due, remainder))
            else:
                # The pin stays in the candidate's retirement list until its
                # staged root exists, including after a release callback fault.
                pass
        result = CorticalScheduleState(cursor, lease, size, time, last, retained,
            deliveries={role: tuple(values) for role, values in deliveries.items()}, concurrency=min(workers, len(selected)))
        lease = None
        # Drop only fully acknowledged source frames, after a reachable owner
        # can retire every pin if a callback fails.
        consumed = [frame.payload for frame in frames if all(frame.payload is not item.payload for item in retained)]
        pinned.clear()
        _retire(region.control_owner, _PayloadPinsRetirement(consumed))
        return states, spikes, counts, result
    except BaseException:
        if result is not None:
            result._release(committed=False)
        else:
            retired = list(pinned)
            if payload is not None and all(payload is not item for item in pinned):
                retired.append(payload)
            controls = region.control_owner
            with controls._lock:
                controls._queue(_PayloadPinsRetirement(retired), retired)
                controls._queue(lease, size=size)
            controls.retire(None, committed=False)
        raise


def capture_schedule(cursor, captures, *, encode=None):
    state = cursor._coordination
    if state is None:
        return None
    element = cursor.states["I"]["activity"].element_size()
    size = state.size + sum(frame.payload.size for frame in state.frames) + 8192
    lease = cursor.region.resources.acquire(size, "Ultra closed native role event capture")
    captures.append((cursor.region.control_owner, lease, size))
    encode = (lambda value: value.detach().clone()) if encode is None else encode
    def value(item): return encode(item)
    return {"format": FORMAT, "version": VERSION, "time": value(state.time),
        "last": {role: value(item) for role, item in state.last.items()},
        "deliveries": state.deliveries, "concurrency": state.concurrency,
        "frames": tuple({"ordinal": frame.ordinal,
            "inputs": value(frame.payload.values["inputs"]), "feedback": value(frame.payload.values["feedback"]),
            "time": value(frame.payload.values["time"]), "mask": value(frame.payload.values["mask"]),
            "sources": {role: value(item) for role, item in frame.payload.values["sources"].items()},
            "branches": None if frame.payload.values["branches"] is None else tuple(value(item) for item in frame.payload.values["branches"]),
            "bestPick": frame.payload.values["best_pick"],
            "due": {role: value(item) for role, item in frame.due.items()},
            "remaining": {role: value(item) for role, item in frame.remaining.items()}} for frame in state.frames)}


def restore_schedule(cursor, state, *, decode=None):
    if state is None:
        if cursor.region.coordination_enabled and cursor.next_index:
            raise ValueError("coordinated cursor lost its native pending/delivered event closure")
        return None
    if not cursor.region.coordination_enabled:
        raise ValueError("uncoordinated cortical operator cannot ignore native event state")
    if (type(state) is not dict or set(state) != {"format", "version", "time", "last", "deliveries", "concurrency", "frames"}
            or state["format"] != FORMAT or type(state["version"]) is not int or state["version"] != VERSION
            or type(state["frames"]) not in (tuple, list) or type(state["concurrency"]) is not int or not 0 <= state["concurrency"] <= 6):
        raise ValueError("native cortical event state has another schema/version")
    batch, width, dtype, device = cursor.batch_size, cursor.region.width, cursor.dtype, cursor.device
    element = cursor.states["I"]["activity"].element_size()
    size = CorticalScheduleState.metadata_bytes(batch, len(state["frames"]), element)
    lease = cursor.region.resources.acquire(size, "Ultra staged native role event restore")
    frames, result = [], None
    try:
        def tensor(value, shape, kind=dtype):
            if decode is not None:
                return decode(value, shape, kind, device)
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != kind or
                    not bool(torch.isfinite(value).all().item())):
                raise ValueError("native role event Tensor changed dtype/shape/finite values")
            return value.detach().to(device=device).clone()
        def roles(value, shape, *, lower=None, upper=None):
            if type(value) is not dict or set(value) != set(CORTICAL_ROLES):
                raise ValueError("native role event lost its six-target closure")
            values = {role: tensor(item, shape) for role, item in value.items()}
            if any((lower is not None and bool((item < lower).any().item()) or
                    upper is not None and bool((item > upper).any().item())) for item in values.values()):
                raise ValueError("native role event exceeds its declared range")
            return values
        time = tensor(state["time"], (batch, 1))
        last = roles(state["last"], (batch, 1), lower=0)
        if bool((time < 0).any().item()) or any(bool((item > time).any().item()) for item in last.values()):
            raise ValueError("native role event clock/update ordering is invalid")
        if type(state["deliveries"]) is not dict or set(state["deliveries"]) != set(CORTICAL_ROLES):
            raise ValueError("native role receiving outcome counts are incomplete")
        deliveries = {}
        for role, values in state["deliveries"].items():
            if (type(values) not in (tuple, list) or len(values) != batch or
                    any(type(item) is not int or not 0 <= item <= cursor.steps[row] for row, item in enumerate(values))):
                raise ValueError("native role receiving count contradicts accepted source events")
            deliveries[role] = tuple(values)
        prior = -1
        for saved in state["frames"]:
            if (type(saved) is not dict or set(saved) != {"ordinal", "inputs", "feedback", "time", "mask", "sources", "branches", "bestPick", "due", "remaining"}
                    or type(saved["ordinal"]) is not int or not prior < saved["ordinal"] < cursor.next_index):
                raise ValueError("native source events are duplicated, reordered or outside their accepted frontier")
            prior = saved["ordinal"]
            branches = saved["branches"]
            if (type(saved["bestPick"]) is not bool or saved["bestPick"] and not cursor.region.best_pick_enabled or
                    branches is not None and (not saved["bestPick"] or type(branches) not in (tuple, list) or len(branches) != 2)):
                raise ValueError("native source compartments lost their explicit pair")
            payload_size = CorticalScheduleState.payload_bytes(cursor, branches is not None)
            payload_lease = cursor.region.resources.acquire(payload_size, "Ultra restored native source activity")
            values, payload = {}, None
            try:
                payload = _Payload(cursor.region.control_owner, payload_lease, payload_size, values)
                values.update(inputs=tensor(saved["inputs"], (batch, width)), feedback=tensor(saved["feedback"], (batch, width)),
                    time=tensor(saved["time"], (batch, 1)), mask=tensor(saved["mask"], (batch,), torch.bool),
                    sources=roles(saved["sources"], (batch, width)),
                    branches=None if branches is None else tuple(tensor(item, (batch, width)) for item in branches), best_pick=saved["bestPick"])
                due = roles(saved["due"], (batch, 1), lower=0)
                remaining = roles(saved["remaining"], (batch, 1), lower=0, upper=1)
                valid = values["mask"].unsqueeze(1)
                if (bool((values["time"] > time).any().item()) or bool((values["time"] < 0).any().item()) or
                        any(bool(((item < values["time"]) | (item > values["time"] + 26.)).any().item()) for item in due.values()) or
                        any(bool((item[~valid] != 0).any().item()) for item in remaining.values()) or
                        any(bool(((1. - remaining[role] > (time - due[role] + 1.).clamp(0., 1.)) & valid).any().item()) for role in CORTICAL_ROLES) or
                        not any(bool(item.any().item()) for item in remaining.values())):
                    raise ValueError("native source event validity/delay/remaining fractions contradict its timestamps")
                frames.append(_Frame(saved["ordinal"], payload, due, remaining))
            except BaseException:
                if payload is not None:
                    payload.release()
                else:
                    _retire(cursor.region.control_owner, payload_lease, size=payload_size)
                raise
        for role in CORTICAL_ROLES:
            for row in range(batch):
                pending = sum(bool(frame.remaining[role][row].item() > 0) for frame in frames)
                if deliveries[role][row] + pending != cursor.steps[row]:
                    raise ValueError("native source queue and delivered outcomes do not close their accepted frontier")
        result = CorticalScheduleState(cursor, lease, size, time, last, frames,
            deliveries=deliveries, concurrency=state["concurrency"])
        return result
    except BaseException:
        for frame in frames:
            frame.payload.release()
        _retire(cursor.region.control_owner, lease, size=size)
        raise


def schedule_tensor_leaves(cursor):
    """Complete explicit schedule sources; no callbacks/reads/allocations."""
    state = cursor._coordination
    if state is None: return
    yield ("time",), state.time
    for role in CORTICAL_ROLES: yield ("last", role), state.last[role]
    for frame in state.frames:
        key = str(frame.ordinal)
        for name in ("inputs", "feedback", "time", "mask"):
            yield ("frame", key, name), frame.payload.values[name]
        for role in CORTICAL_ROLES:
            yield ("frame", key, "sources", role), frame.payload.values["sources"][role]
            yield ("frame", key, "due", role), frame.due[role]
            yield ("frame", key, "remaining", role), frame.remaining[role]
        for index, value in enumerate(frame.payload.values["branches"] or ()):
            yield ("frame", key, "branch", str(index)), value


def _schedule_digest(cursor, *, cpu_only, device_read=None):
    state = cursor._coordination
    digest = hashlib.sha256(b"omni-ultra-native-role-activity-v1\0")
    digest.update(struct.pack("<QQQ?", cursor.batch_size, cursor.region.width, cursor.next_index, state is not None))
    if state is not None:
        def tensor(value):
            if cpu_only and value.device.type != "cpu" and device_read is None:
                raise ValueError("callback-free native schedule source validation requires its explicit CPU adapter")
            digest.update(str((tuple(value.shape), str(value.dtype))).encode("ascii"))
            # Source vectors/time/masks are at most rank2. Row iteration
            # avoids making a whole contiguous copy of strided activity.
            if value.ndim > 2:
                raise ValueError("native role source checksum has an unsupported tensor rank")
            if value.device.type != "cpu" and device_read is not None:
                from .ultra_device_tensor_state import UltraDeviceTensorFamily
                if type(device_read) is not UltraDeviceTensorFamily:
                    raise TypeError("native schedule source needs its exact held GPU family capability")
                for chunk in device_read.chunks(value): digest.update(chunk)
                return
            rows = (value.reshape(1),) if value.ndim == 0 else value.detach()
            for row in rows:
                for chunk in row.reshape(-1).split(8192):
                    digest.update(chunk.cpu().contiguous().numpy().tobytes())
        tensor(state.time)
        for role in CORTICAL_ROLES:
            tensor(state.last[role])
            for value in state.deliveries[role]:
                digest.update(struct.pack("<Q", value))
        for frame in state.frames:
            digest.update(struct.pack("<Q?", frame.ordinal, frame.payload.values["best_pick"]))
            for name in ("inputs", "feedback", "time", "mask"):
                tensor(frame.payload.values[name])
            for role in CORTICAL_ROLES:
                tensor(frame.payload.values["sources"][role])
                tensor(frame.due[role])
                tensor(frame.remaining[role])
            branches = frame.payload.values["branches"]
            digest.update(struct.pack("<?", branches is not None))
            for value in branches or ():
                tensor(value)
    return digest.hexdigest()


def schedule_source_digest(cursor, *, device_read=None):
    """Raw callback-free source guard under an already held owner fence.

    The caller pre-admits 256 KiB scratch. It does not acquire learned control
    scopes, reserve resources, call cancellation, or transfer a device tensor.
    """
    return _schedule_digest(cursor, cpu_only=True, device_read=device_read)


def schedule_digest(cursor):
    """Read-only semantic equivalence under the caller's cursor/control phase."""
    if cursor._coordination is None:
        return _schedule_digest(cursor, cpu_only=False)
    lease = cursor.region.resources.acquire(262144, "Ultra bounded native role activity equivalence")
    try: return _schedule_digest(cursor, cpu_only=False)
    finally: _retire(cursor.region.control_owner, lease, size=262144)


__all__ = ["CorticalScheduleState", "COORDINATION_RANGES", "INITIAL_CODES", "transition",
    "capture_schedule", "restore_schedule", "schedule_digest", "schedule_source_digest", "schedule_tensor_leaves"]
