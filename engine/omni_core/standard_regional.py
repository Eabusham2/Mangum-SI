"""Explicit new-Standard regional revisiting, using existing native16 owners.

No old descriptor/tier opts in implicitly. Learned projection storage is the
ordinary PackedAdaptiveBitLinear; this module adds no floating weight master,
semantic neuron roles, independent decoder, or module-global activity cache.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import threading
import weakref

import torch
from torch import nn

from .expert_activation import causal_expert_sequence
from .standard_regional_layout import (FORMAT, VERSION, standard_regional_geometry,
    standard_regional_inventory, standard_regional_layout, validate_standard_regional_geometry)


class StandardRegionalCleanupError(RuntimeError):
    def __init__(self, owner, *, committed=False):
        super().__init__("Standard regional resource retirement needs explicit retry")
        self.retirement_owner, self.committed = owner, bool(committed)


def _identity(value):
    if type(value) is not str or not value or "\0" in value or len(value.encode("utf-8")) > 4096:
        raise ValueError("Standard regional owner identity is invalid")
    return value


class _Custody:
    def __init__(self, runtime, lease):
        self.runtime, self.lease = runtime, lease
        self._releasing = False
        runtime._custodies.add(self)
    def close(self):
        if self.lease is not None:
            with self.runtime._lock:
                if self._releasing: raise RuntimeError("cannot recursively release Standard regional custody")
                previous = self.runtime._phase
                if previous is None: self.runtime._phase = "resource-retirement"
                self._releasing = True
                try:
                    try: self.lease.release()
                    except BaseException as error:
                        if self not in self.runtime._retired: self.runtime._retired.append(self)
                        raise StandardRegionalCleanupError(self.runtime) from error
                    self.lease = None
                finally:
                    self._releasing = False
                    self.runtime._phase = previous
    def __del__(self):
        try: self.close()
        except BaseException: pass  # Exact runtime retains failed custody.


class _HoldActivity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, state, recent, branches, custody):
        ctx.custody = custody
        return output, state, recent, branches
    @staticmethod
    def backward(ctx, output_gradient, state_gradient, recent_gradient, branch_gradient):
        return output_gradient, state_gradient, recent_gradient, branch_gradient, None


class StandardRegionalState:
    """One private causal frontier, independently owned across forks."""
    def __init__(self, runtime, activity, position, custody, *, recent_input, branches=None):
        self.owner_id, self.geometry = runtime.owner_id, dict(runtime.geometry)
        self.activity, self.position, self._custody = activity, position, custody
        self.recent_input, self.branches = recent_input, branches
        self._runtime, self._closed = weakref.ref(runtime), False
        runtime._states.add(self)
    def validate(self, runtime, *, batch=None, device=None, dtype=None):
        value = self.activity
        if (self._closed or self._runtime() is not runtime or self.owner_id != runtime.owner_id
                or self.geometry != runtime.geometry or type(self.position) is not int or self.position < 0
                or not isinstance(value, torch.Tensor) or value.ndim != 3
                or tuple(value.shape[1:]) != (runtime.regions, runtime.width)
                or batch is not None and value.shape[0] != batch
                or device is not None and value.device != device
                or dtype is not None and value.dtype != dtype or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())):
            raise ValueError("Standard regional state lost its exact finite owner/frontier")
        _validate_fields(value, self.recent_input, self.branches)
        return self
    def record(self):
        runtime = self._runtime()
        if runtime is None: raise ValueError("Standard regional state has no actual owner")
        self.validate(runtime)
        return {"format": FORMAT + "-state", "version": VERSION, "owner": self.owner_id,
            "geometry": dict(self.geometry), "position": self.position, "activity": self.activity,
            "recentInput": self.recent_input, "branches": self.branches}
    def fork(self):
        runtime = self._runtime()
        if runtime is None: raise ValueError("Standard regional fork has no actual owner")
        return runtime.clone_state(self)
    def portable(self):
        owned = self.fork()
        try: return StandardRegionalStateImage(owned.record(), owned=owned)
        except BaseException: owned.close(); raise
    def close(self):
        if self._closed: return
        runtime = self._runtime()
        if runtime is None: raise RuntimeError("Standard activity retirement lost its exact runtime")
        with runtime._lock:
            if runtime._phase is not None or runtime._source_reader is not None and runtime._source_reader.reading:
                raise RuntimeError("cannot retire Standard activity during an active native/source operation")
            self.activity = self.recent_input = self.branches = None
            self._custody.close()
            self._closed = True
    def __del__(self):
        try: self.close()
        except BaseException: pass


class StandardRegionalStateImage:
    """Closed activity bytes; becoming a live frontier requires the real owner."""
    def __init__(self, record, *, owned=None):
        fields = {"format", "version", "owner", "geometry", "position", "activity", "recentInput", "branches"}
        if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT + "-state"
                or type(record["version"]) is not int or record["version"] != VERSION or type(record["geometry"]) is not dict
                or type(record["position"]) is not int or record["position"] < 0):
            raise ValueError("Standard regional activity image has an unknown closed format")
        geometry = record["geometry"]
        expected = validate_standard_regional_geometry(geometry)
        if geometry != expected: raise ValueError("Standard regional activity image geometry differs")
        _identity(record["owner"])
        value = record["activity"]
        if (not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[0] < 1
                or tuple(value.shape[1:]) != (geometry["regions"], geometry["width"])
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError("Standard regional activity image has invalid finite activity")
        _validate_fields(value, record["recentInput"], record["branches"])
        self._record, self._owned = dict(record, geometry=dict(geometry)), owned
    def record(self):
        if self._record is None: raise ValueError("Standard regional activity image is closed")
        return dict(self._record, geometry=dict(self._record["geometry"]))
    def bind_verified(self, runtime):
        if type(runtime) is not StandardRegionalRevisiting:
            raise ValueError("Standard regional image requires its exact verified runtime")
        return runtime.restore_state(self.record())
    def close(self):
        if self._owned is not None: self._owned.close(); self._owned = None
        self._record = None
    def __del__(self):
        try: self.close()
        except BaseException: pass


def _validate_fields(activity, recent, branches):
    if (not isinstance(recent, torch.Tensor) or recent.shape != activity.shape or recent.device != activity.device
            or recent.dtype != activity.dtype or not bool(torch.isfinite(recent).all())):
        raise ValueError("Standard neuron response lost its exact recent-input history")
    if branches is not None and (not isinstance(branches, torch.Tensor)
            or tuple(branches.shape) != (activity.shape[0], activity.shape[1], 2, activity.shape[2])
            or branches.device != activity.device or branches.dtype != activity.dtype
            or not bool(torch.isfinite(branches).all())):
        raise ValueError("Standard neuron compartments have another exact finite frontier")


class StandardRegionalRevisiting(nn.Module):
    """Overlapping regional activity with learned two-way, revisited attention.

    R²+2R+3 native packed projections are declared by standard_regional_layout.
    Every region receives the same source through a different learned map;
    independent sigmoid peer gates allow overlapping contributions, not top-k.
    Later rounds read the *updated* peer state, and later source tokens retain
    the earlier regional history. Revisit count is explicit resource geometry.

    `reserve` must return a real held lease with release(); host construction
    supplies its existing ResourcePolicy. Tests may provide inert tiny ledgers.
    The callback is not a device allocator or proof of OS/RSS containment.
    """
    def __init__(self, width, *, regions=2, revisits=2, owner_id="decoder.standard_regional",
            reserve, generator, working_pager=None, modality_channels=None):
        super().__init__()
        from .model import PackedAdaptiveBitLinear, native_packed_initialization
        self.geometry = standard_regional_geometry(width, regions, revisits)
        self.width, self.regions, self.revisits = width, regions, revisits
        self.owner_id, self.reserve, self.working_pager = _identity(owner_id), reserve, working_pager
        if not callable(reserve): raise ValueError("Standard regional work needs its actual resource owner")
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise ValueError("Standard regional construction needs a private CPU generator")
        self._lock, self._phase, self._closed = threading.RLock(), None, False
        self._retired, self._states, self._custodies, self._metadata = [], weakref.WeakSet(), weakref.WeakSet(), None
        self._source_reader = None
        self._learning_wave = None
        inventory = standard_regional_inventory(width, regions, revisits)
        inventories = [inventory]
        if modality_channels is not None:
            from .standard_sensory_layout import standard_sensory_inventory
            inventories.append(standard_sensory_inventory(width, modality_channels))
        payload = sum(item[name] for item in inventories for name in ("packedLearnedStateBytes", "rowResistanceBytes",
            "gainAndRateBytes", "parallelTopologyControlBytes", "autogradTriggerBytes"))
        with self._operation("construction"):
            scratch, original_rng = None, None
            try:
                self._metadata = self._acquire(sum(item["metadataReserveBytes"] for item in inventories)
                    + payload + inventory["sourceValidationScratchReserveBytes"],
                    "Standard declared regional owners and native16 payload")
                from .standard_regional_tensor_read import StandardRegionalTensorReader, CHUNK_BYTES
                self._source_reader = StandardRegionalTensorReader(
                    torch.empty(CHUNK_BYTES, dtype=torch.uint8, device="cpu"), admit_device=self._admit_device)
                scratch = self._acquire(65536 + min(64, 2 * width) * width * 16,
                    "Standard bounded regional constructor scratch")
                original_rng = generator.get_state()
                self.input, self.bridge = nn.ModuleDict(), nn.ModuleDict()
                self.dynamics, self.branches = nn.ModuleDict(), nn.ModuleDict()
                with native_packed_initialization(generator):
                    for spec in standard_regional_layout(width, regions, revisits):
                        node = PackedAdaptiveBitLinear(spec["inputFeatures"], spec["outputFeatures"], bias=False, scale=spec["scale"])
                        if type(node) is not PackedAdaptiveBitLinear:
                            raise ValueError("Standard construction cannot silently adopt another encoding")
                        group, _, name = spec["name"].partition(".")
                        if group in ("input", "bridge", "dynamics", "branches"): getattr(self, group)[name] = node
                        else: setattr(self, group, node)
                    if modality_channels is not None:
                        from .standard_sensory import StandardSensoryFeedback
                        self.sensory = StandardSensoryFeedback(self, width, modality_channels, generator=generator)
                mark = getattr(self._metadata.lease, "mark_allocated", None)
                if callable(mark): mark(payload)
            except BaseException:
                if original_rng is not None: generator.set_state(original_rng)
                self._closed = True
                if self._source_reader is not None: self._source_reader.close(); self._source_reader = None
                if self._metadata is not None: self._metadata.close()
                raise
            finally:
                if scratch is not None: scratch.close()

    @contextmanager
    def _operation(self, name):
        with self._lock:
            if self._learning_wave is not None: self._learning_wave.require_compute_entry()
            if self._closed or self._phase is not None or self._source_reader is not None and self._source_reader.reading:
                raise RuntimeError("Standard regional operation is closed or recursively entered")
            self._phase = name
            try: yield
            finally: self._phase = None

    def _acquire(self, size, purpose):
        # Register the cleanup holder before the actual policy can issue a
        # RAM token; a failed holder allocation must not orphan that token.
        custody = _Custody(self, None)
        lease = self.reserve(int(size), purpose)
        if lease is None or not callable(getattr(lease, "release", None)):
            raise ValueError("Standard regional admission did not return owned resource custody")
        custody.lease = lease
        return custody

    def _admit_device(self, size, device):
        optional = device.type in {"npu", "tpu", "lpu", "xpu"}
        if device.type not in ("cpu", "mps") and not optional:
            raise RuntimeError("Standard regional native16 arithmetic has no qualified original-device backend")
        if optional:
            from .optional_packed_kernels import native_packed_capability
            if native_packed_capability(str(device), architecture="standard16") is None:
                raise RuntimeError("Standard regional native16 backend has no current qualified packed forward/input-gradient receipt; CPU substitution is not permitted")
        if device.type == "mps":
            from .packed_native_kernel import _metal_library
            if _metal_library() is None:
                raise RuntimeError("Standard regional native16 Metal backend is unavailable; CPU substitution is not permitted")
        pager = self.working_pager
        if pager is not None: pager.admit_compute(size, "Standard regional revisit activity", device=device)
        elif device.type != "cpu":
            raise RuntimeError("Standard regional accelerator activity needs its actual admitted working pager")

    def source_digest(self, value):
        if self._closed or self._source_reader is None: raise RuntimeError("Standard source validation owner is closed")
        return self._source_reader.digest(value)

    def generation_signature(self):
        """Actual native owner revisions, not a new learned-state shadow."""
        first = self.input["r0"]
        pager = first._native_core_pager
        packed = ((id(pager), int(pager.mutation_revision)) if pager is not None else tuple(
            (name, id(value), int(value._version), tuple(value.shape)) for name, value in self.named_buffers()
            if "_autograd_trigger" not in name))
        return self.owner_id, tuple(sorted(self.geometry.items())), packed

    def _new_state(self, activity, position, custody, *, recent_input, branches=None):
        return StandardRegionalState(self, activity, position, custody, recent_input=recent_input, branches=branches)

    def initial_state(self, batch, *, device, dtype, best_pick=False):
        with self._operation("initial-state"):
            if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                raise ValueError("Standard regional state requires a floating activity dtype")
            counts = standard_regional_inventory(self.width, self.regions, self.revisits,
                batch=batch, element_bytes=torch.empty((), dtype=dtype).element_size(), best_pick=best_pick)
            self._admit_device(counts["regionalStateBytes"], torch.device(device))
            held = self._acquire(counts["regionalStateBytes"] + counts["prefixMetadataReserveBytes"],
                "Standard private regional state")
            try:
                shape = (batch, self.regions, self.width)
                return self._new_state(torch.zeros(shape, device=device, dtype=dtype), 0, held,
                    recent_input=torch.zeros(shape, device=device, dtype=dtype),
                    branches=torch.zeros((batch, self.regions, 2, self.width), device=device, dtype=dtype) if best_pick else None)
            except BaseException: held.close(); raise

    def clone_state(self, state):
        with self._operation("fork-state"):
            state.validate(self)
            size = sum(value.numel() * value.element_size() for value in (state.activity, state.recent_input, state.branches) if value is not None)
            self._admit_device(size, state.activity.device)
            held = self._acquire(size + 4096 + state.activity.shape[0] * 32, "Standard independent regional state fork")
            try: return self._new_state(state.activity.clone(), state.position, held, recent_input=state.recent_input.clone(),
                branches=None if state.branches is None else state.branches.clone())
            except BaseException: held.close(); raise

    def restore_state(self, record):
        fields = {"format", "version", "owner", "geometry", "position", "activity", "recentInput", "branches"}
        if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT + "-state"
                or type(record["version"]) is not int or record["version"] != VERSION
                or record["owner"] != self.owner_id or validate_standard_regional_geometry(record["geometry"]) != self.geometry
                or type(record["position"]) is not int or record["position"] < 0):
            raise ValueError("Standard regional restore has another closed owner/geometry")
        value = record["activity"]
        if (not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[0] < 1
                or tuple(value.shape[1:]) != (self.regions, self.width) or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())):
            raise ValueError("Standard regional restore has invalid activity")
        _validate_fields(value, record["recentInput"], record["branches"])
        with self._operation("restore-state"):
            size = sum(part.numel() * part.element_size() for part in (value, record["recentInput"], record["branches"]) if part is not None)
            self._admit_device(size, value.device)
            held = self._acquire(size + 4096 + value.shape[0] * 32, "Standard restored private regional state")
            try: return self._new_state(value.clone(), record["position"], held, recent_input=record["recentInput"].clone(),
                branches=None if record["branches"] is None else record["branches"].clone())
            except BaseException: held.close(); raise

    def step(self, inputs, state, *, context=None, valid=None, best_pick=False, _contributions=None):
        with self._operation("token-transition"):
            if (not isinstance(inputs, torch.Tensor) or inputs.ndim != 2 or inputs.shape[0] < 1
                    or inputs.shape[1] != self.width or not inputs.is_floating_point()
                    or not bool(torch.isfinite(inputs).all())):
                raise ValueError("Standard regional input must be finite [batch,width] activity")
            state.validate(self, batch=inputs.shape[0], device=inputs.device, dtype=inputs.dtype)
            if type(best_pick) is not bool: raise ValueError("Standard neuron branches need an exact Best Pick scope")
            if context is not None and (not isinstance(context, torch.Tensor) or context.shape != inputs.shape
                    or context.device != inputs.device or context.dtype != inputs.dtype or not bool(torch.isfinite(context).all())):
                raise ValueError("Standard regional context differs from its current causal source")
            if valid is not None and (not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool
                    or valid.device != inputs.device or tuple(valid.shape) != (inputs.shape[0],)):
                raise ValueError("Standard regional validity mask differs from its source rows")
            if _contributions is not None:
                from .standard_regional_eligibility import StandardRegionalContribution
                if type(_contributions) is not StandardRegionalContribution:
                    raise ValueError("Standard regional transition needs its exact typed contribution owner")
                _contributions.require_step(self, inputs, best_pick, valid)
            counts = standard_regional_inventory(self.width, self.regions, self.revisits,
                batch=inputs.shape[0], element_bytes=inputs.element_size(), best_pick=best_pick or state.branches is not None)
            self._admit_device(counts["transitionScratchReserveBytes"], inputs.device)
            held = self._acquire(counts["regionalCandidateBytes"] + counts["prefixMetadataReserveBytes"],
                "Standard next regional frontier")
            scratch = None
            try:
                scratch = self._acquire(counts["transitionScratchReserveBytes"], "Standard regional transition scratch")
                def project(name, value):
                    node = self.get_submodule(name)
                    result = node(value)
                    if _contributions is not None: _contributions.capture(name, node, value, result)
                    return result
                cue = torch.zeros_like(inputs) if context is None else context
                old = tuple(state.activity.unbind(1))
                drives = tuple(torch.tanh(project("input.r%d" % i, inputs) + cue) for i in range(self.regions))
                responses, recent, compartments, branch_drives = [], [], [], []
                for region in range(self.regions):
                    alpha, beta = project("dynamics.r%d" % region, inputs + cue + state.recent_input[:, region]).chunk(2, dim=-1)
                    alpha, beta = torch.sigmoid(alpha), torch.sigmoid(beta)
                    responses.append(alpha)
                    recent.append(beta * state.recent_input[:, region] + (1 - beta) * inputs)
                    if best_pick:
                        projected = project("branches.r%d" % region, inputs + cue + recent[-1]).chunk(2, dim=-1)
                        prior = (torch.zeros_like(inputs), torch.zeros_like(inputs)) if state.branches is None else state.branches[:, region].unbind(1)
                        fields = (prior[0] + alpha * (torch.tanh(projected[0]) - prior[0]),
                            prior[1] + beta * (torch.tanh(projected[1]) - prior[1]))
                        compartments.append(torch.stack(fields, dim=1))
                        query = project("query", drives[region] + cue)
                        gates = tuple(torch.sigmoid((query * project("key", field)).sum(-1, keepdim=True) / math.sqrt(self.width)) for field in fields)
                        branch_drives.append(sum(gate * field for gate, field in zip(gates, fields)) / sum(gates).clamp_min(torch.finfo(inputs.dtype).tiny))
                    else: branch_drives.append(torch.zeros_like(inputs))
                values = tuple(before + alpha * (torch.tanh(drive + branch) - before)
                    for before, drive, alpha, branch in zip(old, drives, responses, branch_drives))
                scale = 1. / math.sqrt(self.width)
                for _round in range(self.revisits):
                    queries = tuple(project("query", value + cue) for value in values)
                    keys = tuple(project("key", value + cue) for value in values)
                    updated = []
                    for target in range(self.regions):
                        incoming = torch.zeros_like(inputs)
                        for source in range(self.regions):
                            if source == target: continue
                            gate = torch.sigmoid((queries[target] * keys[source]).sum(-1, keepdim=True) * scale)
                            incoming = incoming + gate * project("bridge.r%d_to_r%d" % (source, target), values[source])
                        target_value = torch.tanh(drives[target] + branch_drives[target] + incoming / math.sqrt(self.regions - 1))
                        updated.append(values[target] + responses[target] * (target_value - values[target]))
                    values = tuple(updated)
                query = project("query", inputs + cue)
                gates = tuple(torch.sigmoid((query * project("key", value)).sum(-1, keepdim=True) * scale) for value in values)
                denominator = sum(gates).clamp_min(torch.finfo(inputs.dtype).tiny)
                readout = sum(gate * value for gate, value in zip(gates, values)) / denominator
                output = inputs + .25 * torch.tanh(project("output", readout))
                activity = torch.stack(values, dim=1)
                recent = torch.stack(recent, dim=1)
                branches = (torch.stack(compartments, dim=1) if best_pick else
                    None if state.branches is None else state.branches.clone())
                if valid is not None:
                    output = torch.where(valid[:, None], output, inputs)
                    activity = torch.where(valid[:, None, None], activity, state.activity)
                    recent = torch.where(valid[:, None, None], recent, state.recent_input)
                    if branches is not None:
                        prior = torch.zeros_like(branches) if state.branches is None else state.branches
                        branches = torch.where(valid[:, None, None, None], branches, prior)
                if not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(activity).all()):
                    raise ValueError("Standard regional computation produced nonfinite activity")
                if torch.is_grad_enabled() and (output.requires_grad or activity.requires_grad):
                    output, activity, recent, branches = _HoldActivity.apply(output, activity, recent, branches, scratch)
                    scratch = None  # The genuine derivative graph owns this charge.
                result = self._new_state(activity, state.position + 1, held, recent_input=recent, branches=branches)
                return output, result
            except BaseException:
                held.close()
                raise
            finally:
                if scratch is not None: scratch.close()

    def sequence(self, inputs, *, state=None, context=None, attention_mask=None, best_pick=False):
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3 or inputs.shape[1] < 1:
            raise ValueError("Standard regional sequence requires nonempty [batch,tokens,width]")
        if context is not None and (not isinstance(context, torch.Tensor) or context.shape != inputs.shape):
            raise ValueError("Standard regional sequence context has another token boundary")
        if attention_mask is not None and (not isinstance(attention_mask, torch.Tensor)
                or attention_mask.dtype != torch.bool or attention_mask.shape != inputs.shape[:2]
                or attention_mask.device != inputs.device):
            raise ValueError("Standard regional sequence mask has another token boundary")
        created = state is None
        current = self.initial_state(inputs.shape[0], device=inputs.device, dtype=inputs.dtype, best_pick=best_pick) if created else state
        outputs, output_lease = [], None
        try:
            counts = standard_regional_inventory(self.width, self.regions, self.revisits,
                batch=inputs.shape[0], element_bytes=inputs.element_size(), sequence_tokens=inputs.shape[1])
            with self._operation("sequence-output-admission"):
                self._admit_device(counts["sequenceOutputReserveBytes"], inputs.device)
                output_lease = self._acquire(counts["sequenceOutputReserveBytes"], "Standard regional sequence output")
            for column in range(inputs.shape[1]):
                from .standard_action_selection import capture_standard_transition
                from contextlib import nullcontext
                with (capture_standard_transition(self, inputs[:, column], current,
                        context=None if context is None else context[:, column], best_pick=best_pick)
                        if column == inputs.shape[1] - 1 else nullcontext(None)) as selected:
                    output, candidate = self.step(inputs[:, column], current,
                        context=None if context is None else context[:, column],
                        valid=None if attention_mask is None else attention_mask[:, column], best_pick=best_pick)
                    if selected is not None: selected.finish(output)
                outputs.append(output)
                if created: current.close()
                current, created = candidate, True
            result = torch.stack(outputs, dim=1)
            if torch.is_grad_enabled() and result.requires_grad:
                result, activity, recent, branches = _HoldActivity.apply(result, current.activity, current.recent_input, current.branches, output_lease)
                current.activity, current.recent_input, current.branches, output_lease = activity, recent, branches, None
            return result, current
        except BaseException:
            if created: current.close()
            raise
        finally:
            if output_lease is not None: output_lease.close()

    def forward(self, inputs, *, context=None, attention_mask=None, best_pick=None):
        if best_pick is None:
            best_pick = self._learning_wave is not None and self._learning_wave.best_pick
        result, state = self.sequence(inputs, context=context, attention_mask=attention_mask, best_pick=best_pick)
        state.close()
        return result

    def retry_cleanup(self):
        with self._lock:
            if self._phase is not None: raise RuntimeError("cannot recursively retire Standard regional custody")
            self._phase = "retirement"
            try:
                while self._retired:
                    self._retired[0].close(); self._retired.pop(0)
            finally: self._phase = None

    def close(self):
        with self._lock:
            sensory = self._modules.get("sensory")
            if sensory is not None:
                sensory.retry_sensory_output_custody()
            for promise in tuple(self.__dict__.get("_contribution_promises", ())):
                promise.retry_cleanup()
            if self._learning_wave is not None:
                raise RuntimeError("Standard regional owner still has an exact logical learning/cleanup wave")
            if self._phase is not None: raise RuntimeError("cannot close an active Standard regional operation")
            if self._source_reader is not None and self._source_reader.reading:
                raise RuntimeError("cannot close Standard during an active source read")
            if any(not state._closed for state in self._states):
                raise RuntimeError("Standard regional owner still has live private frontiers")
            self.retry_cleanup()
            if any(value is not self._metadata and value.lease is not None for value in self._custodies):
                raise RuntimeError("Standard regional owner still has live derivative activity")
            if self._source_reader is not None and self._source_reader.references > 1:
                raise RuntimeError("Standard regional owner still has live source image readers")
            self._closed = True
            if self._source_reader is not None: self._source_reader.close(); self._source_reader = None
            if self._metadata is not None: self._metadata.close(); self._metadata = None


def causal_standard_experts(decoder, hidden, *, attention_mask=None, previous_sum=None, previous_count=0):
    """Existing learned overlap, evaluated against each actual causal prefix."""
    return causal_expert_sequence(decoder, hidden, attention_mask=attention_mask,
        previous_sum=previous_sum, previous_count=previous_count)


def standard_regional_for(decoder):
    """A registered, explicitly constructed owner, never an inferred tier flag."""
    value = decoder.__dict__.get("_modules", {}).get("standard_regional")
    if value is None: return None
    if (type(value) is not StandardRegionalRevisiting or value.width != decoder.config.d_model
            or validate_standard_regional_geometry(value.geometry) != standard_regional_geometry(value.width, value.regions, value.revisits)
            or hasattr(decoder, "_ultra_cortical_region")):
        raise ValueError("Standard regional decoder has another exact owner/geometry")
    return value


__all__ = ["StandardRegionalRevisiting", "StandardRegionalState", "StandardRegionalCleanupError",
    "StandardRegionalStateImage", "causal_standard_experts", "standard_regional_for"]

from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
