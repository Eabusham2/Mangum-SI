"""Read-only aggregate activity over the original format-9 cortical owners."""
import math
import weakref

import torch

from .mini_connected_layout import validate_mini_connected_architecture
from .mini_connected_memory import MiniConnectedMemory
from .mini_native_router import mini_router_owners, mini_router_populations
from .offload import ResourcePolicy
from .spiking import LIFPopulation


_ISSUER = object()
_CONTROLS = ("retention", "threshold_offset", "noise_scale", "ponder_scale")


def _geometry(value, width, label, *, ndim=None):
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype is not torch.float32
            or value.layout is not torch.strided or value.is_conj() or value.is_neg() or not value.ndim
            or (ndim is not None and value.ndim != ndim) or value.shape[-1] != width
            or value.numel() == 0):
        raise ValueError(f"Mini connected {label} needs its actual positive CPU float32 geometry")


def _finite(value, label):
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"Mini connected {label} must be finite")


def _number(value):
    return type(value) in (int, float) and abs(value) <= (1 << 53) - 1 and math.isfinite(value)


def _route_private(router, idea, steps, offset, pager, *, exclude=None):
    # The original Mini route's learned projections and sparse recurrence
    # stay authoritative. Only the two control buffers cross into scratch.
    # Calling router.route(learn=False) itself would still publish LIF ticks.
    def local(router):
        live = router.population
        population = LIFPopulation(live.neurons, live.leak, live.threshold)
        population.membrane = live.membrane.detach().clone()
        population.spike_count = live.spike_count.detach().clone()
        current = router.input_projection(idea).sigmoid()[0]
        previous = torch.zeros_like(population.membrane)
        total = torch.zeros_like(previous)
        for _ in range(steps):
            recurrent = router.synapses(previous)
            spikes, _ = population.step(current + .35 * recurrent, threshold_offset=offset)
            previous = (spikes.detach() > .5).to(torch.float32)
            total.add_(spikes)
        raw = router.output_projection((total / float(steps)).unsqueeze(0))
        return .25 * raw.tanh(), {
            "spike_rate": float((total > 0).float().mean()), "spikes": float(total.sum()),
            "stdp_update": 0., "mean_stability": 0., "active_synapses": float(router.synapses.active_synapse_count()),
        }
    with pager._lock, torch.device("cpu"):
        populations = mini_router_populations(router)
        if exclude is not None and not any(exclude is item for item in populations[1:]):
            raise ValueError("Mini private read cannot omit an unrelated router population")
        primary, metrics = local(router)
        result = idea + primary
        if len(populations) == 1:
            return result, metrics
        spike_rate = metrics["spike_rate"] * router.neurons
        for population in populations[1:]:
            if population is exclude:
                continue
            residual, evidence = local(population)
            if bool(torch.count_nonzero(residual)):
                result = result + residual
            spike_rate += evidence["spike_rate"] * population.neurons
            for key in ("spikes", "active_synapses"):
                metrics[key] += evidence[key]
        metrics["spike_rate"] = spike_rate / (router.total_neurons - (0 if exclude is None else exclude.neurons))
        return result, metrics


class _RouterReadView:
    def __init__(self, cortex):
        self._cortex = cortex

    @property
    def idea_dim(self):
        return sum(self._cortex.widths)

    @property
    def neurons(self):
        return sum(self._cortex.current_router_widths())

    def route(self, idea, steps=4, learn=False, threshold_offset=0.):
        return self._cortex.route(idea, steps=steps, learn=learn, threshold_offset=threshold_offset)


class MiniConnectedCortex:
    """Non-registering view over an issued decoder, not a new learned root."""
    def __init__(self, issuer, decoder, links, descriptor, hosts, policy):
        if issuer is not _ISSUER:
            raise TypeError("Mini connected cortex needs a loaded native graph")
        self._decoder, self._links = weakref.ref(decoder), weakref.ref(links)
        self._descriptor = descriptor
        self._hosts, self._policy = hosts, policy
        self._members = tuple(decoder.regions)
        self._liquid_states = tuple(region.liquid_state for region in self._members)
        self.widths = tuple(region.config.d_model for region in self._members)
        self.vsa_widths = tuple(region.config.vsa_dim for region in self._members)
        self.router_widths = tuple(region.router.neurons for region in self._members)
        self.region_ids = tuple(region.identity.region_id for region in self._members)
        self.router = _RouterReadView(self)

    def _require(self):
        from .mini_connected_decoder import require_mini_connected_hosts

        decoder, links = self._decoder(), self._links()
        if (decoder is None or links is None or decoder.native_core_pager._closed
                or decoder.native_core_pager.shared_resource_policy is not self._policy
                or tuple(decoder.regions) != self._members or decoder.widths != self.widths
                or (decoder.config.d_model, decoder.config.vsa_dim) != (sum(self.widths), sum(self.vsa_widths))
                or require_mini_connected_hosts(decoder, links, self._descriptor) != self._hosts
                or type(getattr(decoder, "mini_memory", None)) is not MiniConnectedMemory):
            raise RuntimeError("Mini connected cortex lost its issued native hosts")
        decoder.mini_memory._require()
        if (tuple(region.router.neurons for region in self._members) != self.router_widths
                or any(region.liquid_state is not state for region, state in zip(self._members, self._liquid_states, strict=True))):
            raise RuntimeError("Mini connected cortex lost its original temporal activity storage")
        return self._members

    def _projection(self, value, widths, field):
        inputs, outputs = sum(widths), sum(self.widths)
        _geometry(value, inputs, field)
        rows = value.numel() // inputs
        regions = self._require()
        with self._policy.reserve_ram(65536 + rows * (inputs + outputs * 2) * 8, f"Mini aggregate {field}"):
            _finite(value, field)
            return torch.cat([getattr(region, field)(part)
                for region, part in zip(regions, value.split(widths, -1), strict=True)], -1)

    def current_router_widths(self):
        return tuple(region.router.total_neurons for region in self._require())

    def parameter_accounting(self):
        from contextlib import ExitStack
        from .mini_application_checkpoint import mini_native_owners_accounting
        from .mini_connected_links import _BANKS, _require_link_bank_graph

        regions = self._require()
        links = self._links()
        binding = _BANKS[links]
        with ExitStack() as stack:
            stack.enter_context(binding.pager._lock)
            for host in self._hosts:
                stack.enter_context(host.memory._operation)
                stack.enter_context(host.memory.pager._lock)
            return mini_native_owners_accounting(self._hosts, _require_link_bank_graph(links, binding),
                descriptors=tuple(region.config.native_architecture for region in regions))

    def learned_checksum(self, *, cortical_only=False):
        """Verify the current learned streams, not parent stamps or activity."""
        from hashlib import sha256
        import json

        from .mini_connected_links import _BANKS, _require_link_bank_graph

        self._require()
        links = self._links()
        binding = _BANKS[links]
        digest = sha256(b"omni-mini-connected-cortical-factors-1\0" if cortical_only else b"omni-mini-connected-learned-factors-1\0")
        digest.update(self._descriptor["sha256"].encode("ascii"))

        def add(scope, pager, owners):
            for owner in sorted(owners, key=lambda item: item._name):
                with owner._exclusive(pager), owner._pin(pager) as pin:
                    seal = owner._publication
                    owner._verify_digests(dict(pin.buffers), seal)
                    digest.update(json.dumps([scope, owner._name, seal.digests], separators=(",", ":")).encode("utf-8"))

        with binding.pager._lock:
            add("links", binding.pager, _require_link_bank_graph(links, binding))
            for region, host in zip(self.region_ids, self._hosts, strict=True):
                memory = host.memory
                with memory._operation, memory.pager._lock:
                    if memory._pending is not None:
                        raise RuntimeError("Connected Mini cannot fingerprint tentative regional learning")
                    add(region, memory.pager, host.forest.owners() if cortical_only else host.owners())
        return digest.hexdigest()

    @torch.no_grad()
    def memory_bridge(self, value):
        return self._projection(value, self.vsa_widths, "memory_bridge")

    @torch.no_grad()
    def idea_adapter(self, value):
        return self._projection(value, self.widths, "idea_adapter")

    @torch.no_grad()
    def liquid(self, inputs, state=None, elapsed=1.):
        """Retain the exact control column of each original regional cell."""
        width = sum(self.widths)
        _geometry(inputs, width, "liquid input", ndim=2)
        if state is not None:
            _geometry(state, width, "liquid state", ndim=2)
            if state.shape != inputs.shape:
                raise ValueError("Mini connected liquid state has another batch")
        if not _number(elapsed) or elapsed < 0:
            raise ValueError("Mini connected liquid needs finite nonnegative elapsed time")
        regions = self._require()
        states = (None,) * len(regions) if state is None else state.split(self.widths, -1)
        with self._policy.reserve_ram(65536 + 128 * inputs.numel() + 128 * len(regions) * inputs.shape[0],
                                      "Mini aggregate liquid activity"):
            _finite(inputs, "liquid input")
            if state is not None:
                _finite(state, "liquid state")
            results = [region.liquid(part, state=previous, elapsed=elapsed)
                for region, part, previous in zip(regions, inputs.split(self.widths, -1), states, strict=True)]
            return (torch.cat([signal for signal, _ in results], -1),
                    {name: torch.stack([controls[name] for _, controls in results], -1) for name in _CONTROLS})

    @torch.no_grad()
    def condition(self, neural, *, recurrent_state=None, return_state=False):
        """Use the existing native causal path with a separate frontier per region."""
        width = sum(self.widths)
        _geometry(neural, width, "condition input", ndim=3)
        regions = self._require()
        if type(return_state) is not bool:
            raise TypeError("Mini connected condition needs an exact frontier return flag")
        if recurrent_state is None:
            recurrent_state = (None,) * len(regions)
        elif type(recurrent_state) is not tuple or len(recurrent_state) != len(regions) or any(
                type(row) is not tuple or len(row) != 3 for row in recurrent_state):
            raise ValueError("Mini connected condition needs one actual temporal frontier per region")
        batch = neural.shape[0]
        current_widths = tuple(region.router.total_neurons for region in regions)
        with self._policy.reserve_ram(
                65536 + 128 * neural.numel() + 128 * batch * (sum(current_widths) + sum(self.vsa_widths)),
                "Mini aggregate conditioned temporal activity"):
            _finite(neural, "condition input")
            for activity, idea_width, neurons in zip(recurrent_state, self.widths, current_widths, strict=True):
                if activity is not None:
                    for value, columns in zip(activity, (idea_width, neurons, neurons), strict=True):
                        _geometry(value, columns, "regional temporal frontier", ndim=2)
                        if value.shape[0] != batch:
                            raise ValueError("Mini regional temporal frontier has another batch")
                        _finite(value, "regional temporal frontier")
            parts = [region.condition(value, recurrent_state=activity, return_state=return_state)
                for region, value, activity in zip(regions, neural.split(self.widths, -1), recurrent_state, strict=True)]
            if not return_state:
                return torch.cat(parts, -1)
            return torch.cat([value for value, _ in parts], -1), tuple(activity for _, activity in parts)

    @torch.no_grad()
    def route(self, idea, *, steps=4, learn=False, threshold_offset=0.):
        if learn is not False:
            raise ValueError("Mini connected router is read-only; no joint STDP publication is admitted")
        width = sum(self.widths)
        _geometry(idea, width, "router idea")
        if idea.shape not in ((width,), (1, width)):
            raise ValueError("Mini connected route needs one exact neural state")
        offsets = threshold_offset if type(threshold_offset) is tuple else (threshold_offset,) * len(self.widths)
        if not _number(steps) or len(offsets) != len(self.widths) or any(not _number(value) for value in offsets):
            raise ValueError("Mini connected route needs finite ticks and one threshold per original region")
        regions = self._require()
        current_widths = tuple(region.router.total_neurons for region in regions)
        with self._policy.reserve_ram(65536 + 128 * (width + sum(current_widths)),
                                      "Mini aggregate read-only router activity"):
            _finite(idea, "router idea")
            parts = idea.reshape(1, width).split(self.widths, -1)
            results = [_route_private(region.router, part, max(1, int(steps)), offset, host.memory.pager)
                for region, part, offset, host in zip(regions, parts, offsets, self._hosts, strict=True)]
            metrics = tuple({"regionId": region_id, **data} for region_id, (_, data) in zip(self.region_ids, results, strict=True))
            return torch.cat([value for value, _ in results], -1), {
                "spike_rate": sum(value["spike_rate"] * count for value, count in zip(metrics, current_widths, strict=True)) / sum(current_widths),
                "spikes": sum(value["spikes"] for value in metrics),
                "stdp_update": 0., "mean_stability": 0., "active_synapses": sum(value["active_synapses"] for value in metrics),
                "regions": metrics,
            }

    @torch.no_grad()
    def temporal_activity(self):
        """Copies of actual live regional buffers; never lend writable owners."""
        regions = self._require()
        with self._policy.reserve_ram(65536 + 16 * (sum(self.widths) + 4 * sum(self.router_widths)),
                                      "Mini aggregate live temporal readout"):
            rows = []
            for region, state, host in zip(regions, self._liquid_states, self._hosts, strict=True):
                with host.memory.pager._lock:
                    _geometry(state, region.config.d_model, "live liquid state", ndim=2)
                    if state.shape[0] != 1:
                        raise ValueError("Mini connected live liquid state needs one original row")
                    mini_router_owners(region.router)
                    router = region.router
                    rows.append({"regionId": region.identity.region_id, "sourceParentId": region.identity.parent_id,
                        "liquidState": state.detach().clone(), "membrane": router.population.membrane.detach().clone(),
                        "spikeCount": router.population.spike_count.detach().clone(), "preTrace": router.synapses.pre_trace.detach().clone(),
                        "postTrace": router.synapses.post_trace.detach().clone()})
            return tuple(rows)


def bind_mini_connected_cortex(decoder, links, architecture):
    """Borrow the original regional cortical roles from one verified loader scope."""
    from .mini_connected_decoder import require_mini_connected_hosts

    descriptor = validate_mini_connected_architecture(architecture)
    hosts = require_mini_connected_hosts(decoder, links, descriptor)
    payer = decoder.native_core_pager.shared_resource_policy
    if (type(payer) is not ResourcePolicy or
            decoder.mini_descriptor_sha256 != descriptor["sha256"] or
            any(host.memory.policy is not payer or host.memory.pager._closed for host in hosts)):
        raise ValueError("Mini connected cortex requires one original root resource policy")
    amount = 65536 + 1024 * max(source["roles"]["core"]["tensorCount"] for source in descriptor["regions"])
    with payer.reserve_ram(amount, "Mini aggregate issued cortical role validation"):
        for host in hosts:
            host.owners()
        cortex = MiniConnectedCortex(_ISSUER, decoder, links, descriptor, hosts, payer)
        cortex._require()
        return cortex
