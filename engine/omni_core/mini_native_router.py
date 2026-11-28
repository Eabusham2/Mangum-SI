"""Plan-bound Mini sparse recurrence and the ordinary persistent LIF policy.

Lateral blocks are zero-born packed LittleBit factors, not dense or radix3
stand-ins. Learning projects local old-trace STDP into those factors, makes
the exact packed candidate visible on the next tick, and publishes the
factor/activity/birth group only after the complete route succeeds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import nullcontext
import math
import struct
import weakref

import torch

from .basic_brain_factory import (
    BasicBrainPlan, BasicBrainRequest, _stream_record, basic_brain_plan_record,
    require_basic_brain_plan,
)
from .basic_router_layout import (
    BasicRouterDeclaration, ROUTER_BLOCK, router_activity_specs, router_block_address,
    router_block_recipe, router_projection_recipes, validate_router_declaration,
)
from .mini_littlebit import choose_layout
from .mini_native_linear import MiniNativeLinear, _LinearFactory, _inference_geometry, _mini_matrix_layouts
from .native_core_paging import NativeCorePager, current_native_core_pager
from .native_projection_construction import native_projection_construction
from .offload import ResourcePolicy


_KEY = object()
_ISSUED = weakref.WeakKeyDictionary()


@dataclass(slots=True)
class _RouterBinding:
    plan: BasicBrainPlan
    pager: NativeCorePager
    declaration: BasicRouterDeclaration
    population: torch.nn.Module
    synapses: torch.nn.Module
    projections: tuple
    activity: tuple
    lease: object
    growth: object
    tails: tuple = ()
    blocks: dict = field(default_factory=dict)
    closed: bool = False


def _record(recipe):
    layout = recipe.layout
    return {"qualifiedName": recipe.qualified_name, "rows": layout.rows, "columns": layout.columns,
        "bias": layout.bias, "scaleBits": struct.unpack("<H", struct.pack("<e", recipe.shared_scale))[0],
        "weightInitialLevel": recipe.weight_initial_level, "biasInitialLevel": recipe.bias_initial_level,
        "weights": _stream_record(layout.weights),
        "biasStream": None if layout.bias_stream is None else _stream_record(layout.bias_stream)}


def _build_leaves(plan, pager, recipes, layouts):
    from .model import PackedAdaptiveBitLinear
    from .mini_checkpoint_context import mini_checkpoint_active

    queue = tuple((BasicBrainRequest(recipe.qualified_name, "linear", recipe), _record(recipe))
                  for recipe in recipes)
    factory = _LinearFactory(plan, pager, queue, layouts)
    try:
        with pager.construction(from_checkpoint=mini_checkpoint_active(pager)), native_projection_construction(factory), torch.device("cpu"):
            leaves = tuple(PackedAdaptiveBitLinear(recipe.layout.columns, recipe.layout.rows,
                bias=recipe.layout.bias, scale=recipe.shared_scale).eval() for recipe in recipes)
            require_basic_brain_plan(plan)
            if factory.failed or factory.cursor != len(queue):
                raise RuntimeError("Mini router did not consume its sealed projection recipes")
            return leaves
    finally:
        factory.closed = True


def _binding(router):
    value = _ISSUED.get(router)
    if value is None:
        raise ValueError("No trusted Mini router binding for this router")
    if value.closed:
        raise RuntimeError("Mini router activity owner is closed")
    return value


def _require_owned(router, binding):
    from .mini_paged_owner import MiniPagedProjection
    from .spiking import LIFPopulation

    declaration = binding.declaration
    if (type(router) is not MiniAssociativeSpikingRouter or router.training
            or router.population is not binding.population or type(router.population) is not LIFPopulation
            or router.synapses is not binding.synapses or type(router.synapses) is not MiniSparseSynapses
            or (router.population.neurons, router.population.leak, router.population.threshold)
                != (declaration.neurons, declaration.leak, declaration.threshold)
            or tuple(router._modules) != ("input_projection", "output_projection", "population", "synapses", "growth")
            or router.growth is not binding.growth or tuple(router.growth) != tuple(tail for tail, _ in binding.tails)
            or tuple(router.parameters())):
        raise RuntimeError("Mini router lost its original owned module closure")
    for name, original in binding.activity:
        if router.get_buffer(name) is not original:
            raise RuntimeError("Mini router replaced original owned temporal activity")
    for name, dtype, shape in router_activity_specs(declaration):
        value = router.get_buffer(name)
        if (value.device.type != "cpu" or value.dtype != {"F32": torch.float32, "I64": torch.int64}[dtype]
                or tuple(value.shape) != shape or value.requires_grad):
            raise RuntimeError("Mini router changed its owned temporal geometry")
    if (int(router.active_prefix_neurons) != declaration.neurons
            or router.region_ends.tolist() != [declaration.neurons]
            or tuple(router.synapses.blocks) != tuple(binding.blocks)):
        raise RuntimeError("Mini router changed its owned sparse population closure")
    views = binding.projections + tuple(("synapses.blocks." + name, view, owner)
        for name, (view, owner) in binding.blocks.items())
    modules = set(router.modules())
    appended = []
    for ordinal, (tail, planned) in enumerate(binding.tails):
        child = _binding(tail)
        if (declaration.module_name != "router" or planned.ordinal != ordinal or child.declaration != planned.declaration
                or child.plan is not binding.plan or child.pager is not binding.pager or child.tails
                or any(view.owner.layout != planned.layouts[view.owner._name] for _, view, _ in child.projections)):
            raise RuntimeError("Mini router has an unrelated appended packed population")
        appended.extend(_require_owned(tail, child))
    owners = tuple(owner for _, _, owner in views) + tuple(appended)
    if len(set(owners)) != len(owners) or set(owners) != modules.intersection(binding.pager._owners):
        raise RuntimeError("Mini router has another owned learned closure")
    for path, view, owner in views:
        recipe = (router_projection_recipes(declaration)[0] if path == "input_projection" else
                  router_projection_recipes(declaration)[1] if path == "output_projection" else
                  router_block_recipe(declaration, path.removeprefix("synapses.blocks.")))
        if (type(view) is not MiniNativeLinear or type(owner) is not MiniPagedProjection
                or router.get_submodule(path) is not view or view.owner is not owner
                or view._pager is not binding.pager or owner._pager is not binding.pager
                or (view.in_features, view.out_features, view.has_bias)
                    != (recipe.layout.columns, recipe.layout.rows, recipe.layout.bias)
                or (owner.layout.rows, owner.layout.cols, owner._has_bias)
                    != (recipe.layout.rows, recipe.layout.columns, recipe.layout.bias)
                or binding.pager._owners[owner].name != declaration.module_name + "." + path):
            raise RuntimeError("Mini router replaced an original owned projection")
    for module in modules:
        if module.training or any(getattr(module, name, {}) for name in
                ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")):
            raise RuntimeError("Mini router owned inference refuses training/hooks")
    return owners


class MiniSparseSynapses(torch.nn.Module):
    """Allocated 64x64 lateral factor tiles; no possible NxN storage."""

    def __init__(self, key, declaration):
        if key is not _KEY:
            raise TypeError("Mini sparse recurrence requires its planned router")
        super().__init__()
        self.blocks = torch.nn.ModuleDict()
        self._declaration = declaration
        self._router = None
        for name in ("pre_trace", "post_trace"):
            self.register_buffer(name, torch.zeros(declaration.neurons, dtype=torch.float32, device="cpu"))
        for name in ("plasticity_events", "decay_cycles"):
            self.register_buffer(name, torch.tensor(0, dtype=torch.int64, device="cpu"))
        self.training = False

    def _original(self):
        router = None if self._router is None else self._router()
        binding = _binding(router)
        _require_owned(router, binding)
        return router, binding

    def allocate_block(self, key):
        """Append an explicit zero-born lateral factor tile, never an STDP update."""
        _, binding = self._original()
        router_block_address(binding.declaration, key)
        pager = binding.pager
        if current_native_core_pager() is not None:
            raise RuntimeError("Mini lateral birth cannot overlap another construction")
        with pager._lock:
            if key in binding.blocks:
                return binding.blocks[key][0]
            recipe = router_block_recipe(binding.declaration, key)
            if any(item.name == recipe.qualified_name for item in pager._owners.values()):
                raise ValueError("Mini lateral path already has an existing owner")
            # A learned lateral tile is not in the immutable born inventory.
            # Its established dynamic format is the same under both profiles.
            dynamic = {recipe.qualified_name: choose_layout(recipe.layout.rows, recipe.layout.columns)}
            (view,) = _build_leaves(binding.plan, pager, (recipe,), dynamic)
            self.blocks[key] = view
            binding.blocks[key] = (view, view.owner)
            return view

    def forward(self, previous):
        _, binding = self._original()
        if torch.is_grad_enabled():
            raise RuntimeError("Mini sparse recurrence currently requires no_grad inference")
        _inference_geometry(previous, binding.declaration.neurons)
        if previous.shape != (binding.declaration.neurons,) or not bool(previous.isfinite().all()):
            raise ValueError("Mini recurrence requires one finite per-neuron activity vector")
        n = binding.declaration.neurons
        with binding.pager._lock, binding.pager.shared_resource_policy.reserve_ram(
                4096 + 16 * n + 16 * ROUTER_BLOCK, "Mini allocated sparse recurrent read"):
            result = torch.zeros(n, dtype=torch.float32, device="cpu")
            for key in sorted(binding.blocks, key=lambda name: router_block_address(binding.declaration, name)[:2]):
                _, _, r0, c0, rows, columns = router_block_address(binding.declaration, key)
                padded = torch.zeros((1, ROUTER_BLOCK), dtype=torch.float32, device="cpu")
                padded[0, :columns].copy_(previous[c0:c0 + columns])
                block = self.blocks[key](padded)
                result[r0:r0 + rows].add_(block[0, :rows])
            if not bool(result.isfinite().all()):
                raise ValueError("Mini recurrence produced unrepresentable activity")
            return result

    def _advance_traces(self, pre, post):
        """Basic per-neuron timing policy, called inside paired STDP."""
        _, binding = self._original()
        n = binding.declaration.neurons
        if torch.is_grad_enabled():
            raise RuntimeError("Mini timing state requires no_grad")
        for value in (pre, post):
            _inference_geometry(value, n)
            if value.shape != (n,) or not bool(value.isfinite().all()):
                raise ValueError("Mini timing requires finite per-neuron pre/post activity")
        declaration = binding.declaration
        self.pre_trace.mul_(math.exp(-1. / max(declaration.tau_pre, 1e-3))).add_(pre)
        self.post_trace.mul_(math.exp(-1. / max(declaration.tau_post, 1e-3))).add_(post)

    def active_synapse_count(self):
        """Count effective nonzero contacts in bounded factor reads, not bits."""
        _, binding = self._original()
        count = 0
        for key, (view, owner) in binding.blocks.items():
            _, _, _, _, rows, columns = router_block_address(binding.declaration, key)
            with owner.inference(pager=binding.pager) as source:
                for column in range(columns):
                    basis = [0.] * ROUTER_BLOCK
                    basis[column] = 1.
                    count += sum(value != 0. for value in source.projection.forward(basis)[:rows])
        return count

    def stability_mean(self, prefix=None):
        return 0.

    @torch.no_grad()
    def decay_unused(self, amount=1e-4):
        """Forget unused lateral strength in the existing Mini factor owners."""
        from .mini_paged_owner import mini_group_update

        if type(amount) not in (int, float) or not math.isfinite(amount):
            raise ValueError("Mini lateral decay requires a finite amount")
        amount = max(0., min(float(amount), 1.))
        _, binding = self._original()
        pager = binding.pager
        with pager._lock:
            if int(self.decay_cycles) == (1 << 63) - 1:
                raise ValueError("Mini lateral decay cycles cannot overflow")
            active = tuple((key, owner) for key, (_, owner) in binding.blocks.items())
            if not amount or not active:
                self.decay_cycles.add_(1)
                return
            cycle = self.decay_cycles.clone()
            try:
                with mini_group_update(pager, tuple((owner, owner.revision) for _, owner in active)) as updates:
                    for (key, _), update in zip(active, updates, strict=True):
                        _, _, r0, c0, rows, columns = router_block_address(binding.declaration, key)
                        # Both LittleBit paths share a logical contact space.
                        # Per-neuron trace activity protects its row and column
                        # scales; no dense contact matrix is reconstructed.
                        after = 1. - .5 * amount / (1. + self.post_trace[r0:r0 + rows].abs())
                        before = 1. - .5 * amount / (1. + self.pre_trace[c0:c0 + columns].abs())
                        state = update.training_state
                        for path in (state.primary, state.residual):
                            if path is not None:
                                path.h[:rows].mul_(after)
                                path.g[:columns].mul_(before)
                        update.publish()
                    self.decay_cycles.add_(1)
            except BaseException:
                self.decay_cycles.copy_(cycle)
                raise


class MiniAssociativeSpikingRouter(torch.nn.Module):
    def __init__(self, key, declaration, projections):
        if key is not _KEY:
            raise TypeError("Mini router requires an issued constructor")
        from .spiking import LIFPopulation

        super().__init__()
        self.input_projection, self.output_projection = projections
        self.population = LIFPopulation(declaration.neurons, declaration.leak, declaration.threshold)
        self.synapses = MiniSparseSynapses(_KEY, declaration)
        self.growth = torch.nn.ModuleList()
        self.register_buffer("active_prefix_neurons", torch.tensor(declaration.neurons, dtype=torch.int64, device="cpu"))
        self.register_buffer("region_ends", torch.tensor([declaration.neurons], dtype=torch.int64, device="cpu"))
        self.eval()

    @property
    def idea_dim(self):
        return _binding(self).declaration.idea_dim

    @property
    def neurons(self):
        return _binding(self).declaration.neurons

    @property
    def total_neurons(self):
        binding = _binding(self)
        return binding.declaration.neurons + sum(planned.declaration.neurons for _, planned in binding.tails)

    @torch.no_grad()
    def reset_activity(self):
        binding = _binding(self)
        with binding.pager._lock:
            _require_owned(self, binding)
            self.population.reset()
            self.synapses.pre_trace.zero_()
            self.synapses.post_trace.zero_()
            for tail, _ in binding.tails:
                tail.reset_activity()

    def route(self, idea, steps=4, learn=True, threshold_offset=0.):
        binding = _binding(self)
        if not binding.tails:
            return self._route_local(idea, steps, learn, threshold_offset)
        if torch.is_grad_enabled():
            raise RuntimeError("Mini router currently requires eval/no_grad inference")
        _require_owned(self, binding)
        payer = binding.pager.shared_resource_policy
        with (torch.inference_mode(False), torch.no_grad(), binding.pager._lock,
              payer.reserve_ram(65536 + sum(4 * plan.activity_bytes + 16 * self.idea_dim for _, plan in binding.tails),
                                "Mini append-only population routing and temporal rollback")):
            histories = tuple((value, value.detach().clone()) for tail, _ in binding.tails for _, value in _binding(tail).activity)
            try:
                # Same unmodified cue for every population. Extension activity
                # does not alter the old route or its STDP transaction.
                residuals = [tail._route_local(idea, steps, False, threshold_offset, residual_only=True)[0] for tail, _ in binding.tails]
                if any(not bool(torch.isfinite(residual).all()) for residual in residuals):
                    raise ValueError("Mini appended population produced a nonfinite outward residual")
                output, metrics = self._route_local(idea, steps, learn, threshold_offset)
                for residual in residuals:
                    if bool(torch.count_nonzero(residual)):  # Preserve the exact old bytes, including signed zero, at birth.
                        output = output + residual
                return output, {**metrics, "router_population_neurons": float(self.total_neurons)}
            except BaseException:
                for value, old in histories:
                    value.copy_(old)
                raise

    def _route_local(self, idea, steps, learn, threshold_offset, *, residual_only=False):
        binding = _binding(self)
        if (type(learn) is not bool or type(steps) not in (int, float) or not math.isfinite(steps)
                or type(threshold_offset) not in (int, float) or not math.isfinite(threshold_offset)):
            raise ValueError("Mini route needs finite ticks/threshold and an exact learning flag")
        if torch.is_grad_enabled():
            raise RuntimeError("Mini router currently requires eval/no_grad inference")
        if learn and torch.is_inference_mode_enabled():
            # Owner publication needs real version counters even when callers
            # supply inference-mode activations. Do not enable gradients.
            with torch.inference_mode(False), torch.no_grad():
                return self._route_local(idea, steps, True, threshold_offset, residual_only=residual_only)
        _require_owned(self, binding)
        _inference_geometry(idea, self.idea_dim)
        if idea.ndim == 1:
            idea = idea.unsqueeze(0)
        if tuple(idea.shape) != (1, self.idea_dim) or not bool(idea.isfinite().all()):
            raise ValueError("Mini route requires one finite CPU F32 idea")
        steps = max(1, int(steps))
        n = self.neurons
        with binding.pager._lock, binding.pager.shared_resource_policy.reserve_ram(
                327680 + 128 * n + 32 * self.idea_dim, "Mini sparse LIF route activity"):
            from .mini_router_learning import mini_router_learning

            scope = mini_router_learning(self, binding) if learn else nullcontext(None)
            with scope as transaction:
                projected = self.input_projection(idea).sigmoid()[0]
                previous = torch.zeros(n, dtype=torch.float32, device="cpu")
                total = torch.zeros_like(previous)
                total_update = 0.
                for _ in range(steps):
                    recurrent = (self.synapses(previous) if transaction is None else transaction.recurrent(previous))
                    current = projected + .35 * recurrent
                    spikes, _ = self.population.step(current, threshold_offset=float(threshold_offset))
                    hard = (spikes.detach() > .5).to(torch.float32)
                    if transaction is not None:
                        total_update += transaction.step(previous, hard)
                    previous = hard
                    total.add_(spikes)
                raw = self.output_projection((total / float(steps)).unsqueeze(0))
                residual = .25 * raw.tanh()
                output = residual if residual_only else idea + residual
                metrics = {"spike_rate": float((total > 0).float().mean()), "spikes": float(total.sum()),
                    "stdp_update": total_update, "mean_stability": 0.,
                    "active_synapses": float(self.synapses.active_synapse_count() if transaction is None
                                             else transaction.active_synapses())}
            return output, metrics

    def close(self):
        binding = _ISSUED.get(self)
        if binding is not None and not binding.closed:
            for tail, _ in reversed(binding.tails):
                tail.close()
            binding.closed = True
            binding.lease.release()
            self._activity_finalizer.detach()


def _construct_bound_router(plan, weights, declaration, recipes, layouts):
    amount = sum(math.prod(shape) * {"F32": 4, "I64": 8}[dtype]
                 for _, dtype, shape in router_activity_specs(declaration))
    lease = weights.shared_resource_policy.reserve_ram(amount + 4096, "Mini persistent router temporal activity")
    old_owners = set(weights._owners)
    try:
        projections = _build_leaves(plan, weights, recipes, layouts)
        with torch.inference_mode(False), torch.device("cpu"):
            router = MiniAssociativeSpikingRouter(_KEY, declaration, projections)
        activity = tuple((name, router.get_buffer(name)) for name, _, _ in router_activity_specs(declaration))
        views = tuple((path, view, view.owner) for path, view in
                      zip(("input_projection", "output_projection"), projections, strict=True))
        binding = _RouterBinding(plan, weights, declaration, router.population, router.synapses, views, activity, lease, router.growth)
        _ISSUED[router] = binding
        router.synapses._router = weakref.ref(router)
        _require_owned(router, binding)
        lease.mark_allocated(amount)
        router._activity_finalizer = weakref.finalize(router, lease.release)
        return router
    except BaseException:
        try:
            for owner in reversed(tuple(owner for owner in weights._owners if owner not in old_owners)):
                if not weights._owners[owner].name.startswith(declaration.module_name + "."):
                    raise RuntimeError("Mini router construction cannot retire an unrelated owner")
                weights.retire(owner)
        finally:
            lease.release()
        raise


def construct_mini_router(plan, weights, *, _matrix_layouts=None):
    """Build only the source-fixed router role, without constructing a brain."""
    if (type(plan) is not BasicBrainPlan or type(weights) is not NativeCorePager
            or type(weights.shared_resource_policy) is not ResourcePolicy
            or current_native_core_pager() is not None):
        raise TypeError("Mini router requires its exact trusted plan and weight pager")
    require_basic_brain_plan(plan)
    requests = tuple(item for item in plan.requests if item.kind == "router")
    if len(requests) != 1 or requests[0].module_path != "router":
        raise ValueError("Mini router requires one exact planned router declaration")
    declaration = validate_router_declaration(requests[0].declaration)
    recipes = router_projection_recipes(declaration)
    records = {item["qualifiedName"]: item for item in basic_brain_plan_record(plan)["owners"]}
    if any(records.get(recipe.qualified_name) != _record(recipe) for recipe in recipes):
        raise ValueError("Mini router projections differ from the sealed plan recipes")
    layouts = _mini_matrix_layouts(plan, _matrix_layouts)
    if not weights._lock.acquire(blocking=False):
        raise RuntimeError("Mini router requires exclusive pager construction")
    try:
        if any(item.name == "router" or item.name.startswith("router.") for item in weights._owners.values()):
            raise ValueError("Mini router cannot replace an existing owner graph")
        return _construct_bound_router(plan, weights, declaration, recipes, layouts.owners)
    finally:
        weights._lock.release()


def append_mini_router_population(router, neurons, *, _selected=None):
    """Keep every original projection/control and append one actual native operator."""
    from .mini_checkpoint_context import mini_checkpoint_active
    from .mini_native_linear import _LEARNING
    from .mini_router_growth import declare_mini_router_population

    binding = _binding(router)
    pager = binding.pager
    with pager._lock:
        old = _require_owned(router, binding)
        if (binding.declaration.module_name != "router" or current_native_core_pager() is not None or _LEARNING.get() is not None
                or any(pager._owners[owner].pins for owner in old)
                or mini_checkpoint_active(pager) != (_selected is not None)):
            raise ValueError("Mini router population append requires the original quiescent owner or its selected cold restore")
        planned = declare_mini_router_population(binding.plan, len(binding.tails), neurons)
        if (_selected is not None and _selected != planned
                or any(item.name.startswith(planned.declaration.module_name + ".") for item in pager._owners.values())):
            raise ValueError("Mini router cannot borrow another packed population plan or replace an existing owner")
        child = _construct_bound_router(binding.plan, pager, planned.declaration, planned.recipes, planned.layouts)
        previous = binding.tails
        try:
            router.growth.append(child)
            binding.tails = (*previous, (child, planned))
            if _require_owned(router, binding)[:len(old)] != old:
                raise RuntimeError("Mini router append changed an original packed owner")
            # The actual packed rank-one map and bias must be exactly zero for
            # every cue, not just for a probe whose signed terms may cancel.
            if _selected is None and mini_router_population_outward_effect(router, child):
                raise ValueError("Mini appended router must have no outward effect at birth")
            return planned.wire()
        except BaseException:
            binding.tails = previous
            if len(router.growth) > len(previous):
                del router.growth[-1]
            for owner in reversed(mini_router_owners(child)):
                pager.retire(owner)
            child.close()
            raise


def mini_router_growth_rows(router):
    binding = _binding(router)
    with binding.pager._lock:
        _require_owned(router, binding)
        return tuple(plan.wire() for _, plan in binding.tails)


def mini_router_populations(router):
    """Exact base-then-append ordering; no foreign graph or tensor views."""
    binding = _binding(router)
    _require_owned(router, binding)
    return (router, *(tail for tail, _ in binding.tails))


def mini_router_population_outward_effect(router, population):
    from .mini_router_growth import rank_one_router_outward_effect

    if not any(population is tail for tail in mini_router_populations(router)[1:]):
        raise ValueError("Mini appended readout must belong to this original router")
    owner = population.output_projection.owner
    with owner.inference(pager=_binding(router).pager) as source:
        return rank_one_router_outward_effect(source.projection.layout, source.projection.payload,
                                              bias_nonzero=any(value != 0. for value in source.bias))


def train_mini_router_population_residual(router, population, cue, *, steps=4):
    """Read a real appended native operator through its caller's QAT transaction."""
    from .mini_native_linear import _LEARNING, mini_training_binding

    if (not torch.is_grad_enabled() or type(steps) is not int or not 1 <= steps <= 4
            or type(cue) is not torch.Tensor or cue.shape != (1, router.idea_dim)
            or not any(population is tail for tail in mini_router_populations(router)[1:])):
        raise ValueError("Mini growth learning requires its exact appended native projection transactions")
    read = mini_training_binding(population.input_projection)
    write = mini_training_binding(population.output_projection)
    if read is None or write is None or read[1] is not write[1]:
        raise ValueError("Mini growth learning must not borrow a foreign publication or cue")
    read[1].enter_context(_binding(router).pager.shared_resource_policy.reserve_ram(
        65536 + steps * (256 * population.neurons + 16 * router.idea_dim), "Mini appended router causal QAT activity"))
    projected = population.input_projection(cue).sigmoid()
    membrane = population.population.membrane.detach().expand_as(projected)
    previous, total = torch.zeros_like(projected), torch.zeros_like(projected)
    threshold = population.population.threshold
    for _ in range(steps):
        token = _LEARNING.set(None)
        try:
            with torch.no_grad():
                recurrence = torch.stack([population.synapses(row) for row in previous])
        finally:
            _LEARNING.reset(token)
        current = projected + .35 * recurrence
        membrane = membrane * population.population.leak + current
        hard = (membrane >= threshold).to(projected)
        membrane = membrane - hard * threshold
        soft = torch.sigmoid((current - threshold) * 8.)
        total = total + (hard + soft - soft.detach())
        previous = hard.detach()
    return .25 * population.output_projection(total / steps).tanh()


def mini_router_owners(router):
    """Return the exact original projections and all currently allocated tiles."""
    binding = _binding(router)
    with binding.pager._lock:
        return _require_owned(router, binding)
