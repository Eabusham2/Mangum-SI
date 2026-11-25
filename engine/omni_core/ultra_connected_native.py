"""Actual connected native graph assembled from private preserved parents.

No AdaptiveBrain/OmniDecoder initializer is called. Existing connected decoder,
one-sampler, causal workspace and media methods operate on the real transferred
parent modules. Every added learned map is a directly owned packed26 leaf.
The complete Store/host caller retains isolated parent runtime custody until
the returned composition has passed its global publication boundary.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import copy
import hashlib
import json

import torch
from torch import nn

from . import connected_regions as connected
from . import model as native
from .liquid import LiquidController
from .spiking import AssociativeSpikingRouter
from .ultra_native_construction import UltraNativeConstruction
from .ultra_native_factory import UltraNativeFactoryResult
from .ultra_connected_ownership import UltraConnectedComponent, UltraCompositeDomain


class _CloseRetirement:
    def __init__(self, owner): self.owner = owner
    def release(self): self.owner.close()


@dataclass(frozen=True)
class UltraExchangeEdge:
    source: int
    target: int
    projection: object
    slot_key: str


@dataclass(frozen=True)
class UltraNativeParent:
    component: UltraConnectedComponent
    config: object
    liquid_state: torch.Tensor

    def __post_init__(self):
        if type(self.component) is not UltraConnectedComponent or getattr(self.config, "hardware_tier", None) != "ultra-workstation":
            raise ValueError("native connected parents require exact26-level Ultra source geometry")
        root = self.component.root
        for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
            if not isinstance(getattr(root, name, None), nn.Module):
                raise ValueError("native connected parent lost one of its actual six source modules")
        if (type(self.liquid_state) is not torch.Tensor or self.liquid_state.shape != (1, self.config.idea_dim)
                or self.liquid_state.dtype != torch.float32 or not bool(torch.isfinite(self.liquid_state).all())):
            raise ValueError("connected parent must preserve its actual finite retained liquid activity")


def _exchange(backend, widths):
    result = object.__new__(connected.RegionExchange)
    nn.Module.__init__(result)
    result.widths, result.bridges = connected._widths(widths), nn.ModuleDict()
    edges = []
    for target, target_width in enumerate(widths):
        for source, source_width in enumerate(widths):
            if source == target: continue
            view = native.PackedAdaptiveBitLinear(source_width, target_width, bias=False)
            backend.initialize_fresh_projection(view, level=0)
            key = f"r{source}_to_r{target}"
            result.bridges[key] = view
            edges.append(UltraExchangeEdge(source, target, view, key))
    result.__dict__["_ultra_connected_edges"] = tuple(edges)
    return result


def _new_bridge_source(config, parents, backend):
    """Only NEW owners enter the fresh backend's constructor journal."""
    from .native_projection_construction import construct_native_substrate
    from .vsa import NeuralSubstrate
    from .ultra_native_regional import UltraRegionalHeads
    root, widths = nn.Module(), tuple(value.config.d_model for value in parents)
    root.workspace_exchange = _exchange(backend, widths)
    root.cortical_exchange = _exchange(backend, widths)
    root.argument_exchange = _exchange(backend, widths)
    root.recall_projections = nn.ModuleList()
    for value in parents:
        view = native.PackedAdaptiveBitLinear(value.config.d_model, value.config.vsa_dim, bias=False)
        backend.initialize_fresh_projection(view, level=0)
        root.recall_projections.append(view)
    root.selector = native.PackedAdaptiveBitLinear(config.idea_dim, len(parents), bias=True)
    backend.initialize_fresh_projection(root.selector, level=0)
    root.memory_bridge = native.PackedAdaptiveBitLinear(config.vsa_dim, config.idea_dim, bias=True)
    root.idea_adapter = nn.Sequential(native.PackedAdaptiveBitLinear(config.idea_dim, config.idea_dim * 2, bias=True),
        nn.SiLU(), native.PackedAdaptiveBitLinear(config.idea_dim * 2, config.idea_dim, bias=True))
    root.router = AssociativeSpikingRouter(config.idea_dim, config.router_neurons,
        leak=config.membrane_leak, threshold=config.firing_threshold, learning_rate=config.stdp_learning_rate,
        tau_pre=config.stdp_tau_pre, tau_post=config.stdp_tau_post, a_plus=config.stdp_a_plus,
        a_minus=config.stdp_a_minus, metaplasticity_rate=config.metaplasticity_rate if config.metaplasticity else 0.)
    root.liquid = LiquidController(config.idea_dim, mode=config.liquid_mode, solver_steps=config.liquid_steps)
    root.ultra_regional = UltraRegionalHeads(config.idea_dim, config.modality_channels, native.ACTION_KINDS, backend=backend)
    root.memory = construct_native_substrate(NeuralSubstrate, (config.vsa_dim,), {"seed": config.seed})
    # Named, Torch-free preflight and the ACTUAL source share one exact layout
    # contract. Do not publish an unbilled new map or a fictional fresh decoder.
    from .ultra_connected_layout import connected_bridge_layout
    from .ultra_torch import UltraPackedLinear
    shape = {"ideaDimensions": config.idea_dim, "vsaDimensions": config.vsa_dim,
        "routerNeurons": config.router_neurons, "modalityChannels": config.modality_channels, "liquidMode": config.liquid_mode}
    expected = connected_bridge_layout(tuple({"dModel": value.config.d_model, "vsaDimensions": value.config.vsa_dim}
        for value in parents), shape)
    actual = {name: module for name, module in root.named_modules() if type(module) is UltraPackedLinear}
    if set(actual) != {spec["name"] for spec in expected}:
        raise ValueError("native connected source differs from its exact new-owner preflight closure")
    for spec in expected:
        owner = actual[spec["name"]].owner
        if ((owner.matrix.rows, owner.matrix.columns) != (spec["outputFeatures"], spec["inputFeatures"]) or
                (0 if owner.bias_matrix is None else owner.bias_matrix.columns) != spec["biasColumns"]):
            raise ValueError("native connected source geometry differs from its declared packed owner: " + spec["name"])
    return root


def _region(parent, recall_projection, capacity, workspace_slots):
    # This wrapper owns no alternate decoder/model and never runs a parent
    # constructor. It registers the exact staged original source destinations.
    result = object.__new__(connected.NativeRegion)
    nn.Module.__init__(result)
    component = parent.component
    result.identity = connected.RegionIdentity(component.region_id, component.parent_ids[0], component.complete_sha256)
    result.config = copy.copy(parent.config)
    result.config.max_seq_len = capacity
    for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
        setattr(result, name, getattr(component.root, name))
    result.register_buffer("liquid_state", parent.liquid_state)
    result.recall_projection = recall_projection
    from .connected_recall_binding import ConnectedRecallBinding
    memory = component.root.memory
    result.attach_recall(ConnectedRecallBinding(memory, workspace_slots))
    result.attach_memory_learning(lambda cue, event_key, importance, source=memory:
        source.learn_vector(cue, fingerprint=event_key, kind="connected-experience",
            source="shared-neural-workspace", importance=importance))
    return result


def _argument_head(regions, widths, exchange):
    result = object.__new__(connected.ConnectedArgumentHead)
    nn.Module.__init__(result)
    object.__setattr__(result, "_borrowed_learning_heads", tuple(region.decoder.action_argument_head for region in regions))
    result.dimensions = sum(widths)
    result.condition = connected._JoinedArgumentCondition(regions, widths)
    result.token_embedding = connected._JoinedArgumentEmbedding(regions, widths)
    transition = object.__new__(connected._JoinedArgumentTransition)
    connected._BorrowedRegionalModule.__init__(transition, regions, widths)
    transition.exchange = exchange
    result.transition, result.output = transition, connected._JoinedArgumentOutput(regions, widths)
    result.register_buffer("training_steps", torch.tensor(sum(int(region.decoder.action_argument_head.training_steps) for region in regions)))
    result.register_buffer("grounded_steps", torch.tensor(sum(int(region.decoder.action_argument_head.grounded_steps) for region in regions)))
    keys = {}
    for region in regions:
        for key, updates in zip(region.decoder.action_argument_head.route_keys, region.decoder.action_argument_head.grounded_route_updates):
            raw = bytes(key.detach().cpu().tolist())
            keys[raw] = max(keys.get(raw, 0), int(updates))
    result.register_buffer("route_keys", torch.tensor([list(key) for key in keys], dtype=torch.uint8).reshape(-1, 32))
    result.register_buffer("grounded_route_updates", torch.tensor(list(keys.values()), dtype=torch.long))
    return result


def _decoder(config, regions, bridges):
    result = object.__new__(connected.ConnectedOmniDecoder)
    nn.Module.__init__(result)
    widths = tuple(region.config.d_model for region in regions)
    result.config, result.native_core_pager = config, None
    result.regions, result.widths = nn.ModuleList(regions), widths
    result.embedding, result.final_norm = connected._JoinedEmbedding(regions, widths), connected._JoinedNorm(regions, widths)
    result.language_head = connected._JoinedHead(regions, widths, "language_head")
    result.action_policy = connected._JoinedHead(regions, widths, "action_policy")
    result.internal_action_policy = connected._JoinedHead(regions, widths, "internal_action_policy")
    result.tool_route_head = connected.ConnectedToolRouteHead(regions, widths)
    result.action_argument_head = _argument_head(regions, widths, bridges.argument_exchange)
    result.workspace_exchange, result.cortical_exchange = bridges.workspace_exchange, bridges.cortical_exchange
    result.global_workspace = connected._JoinedWorkspace(regions, widths, result.workspace_exchange)
    result.memory_projection = connected._JoinedMemoryProjection(regions, widths)
    result.workspace_strength = connected._BorrowedGains(regions, widths, "workspace_strength")
    result.memory_strength = connected._BorrowedGains(regions, widths, "memory_strength")
    result._refresh_views()
    result.last_generation_cache_mode, result.last_generation_stop_reason = "not-started", "not-started"
    result.last_region_activity = ()
    result._origin_layout = [(len(region.decoder.blocks), region.decoder.expert_count) for region in regions]
    return result


def _modalities(decoder, bridges):
    result = object.__new__(connected.ConnectedModalityHub)
    nn.Module.__init__(result)
    object.__setattr__(result, "connected_decoder", decoder)
    result.config, result.widths = decoder.config, decoder.widths
    result.selector, result.ultra_regional = bridges.selector, bridges.ultra_regional
    result.imagination_selector = connected._ConnectedImaginationSelector(result)
    for kind in ("vision", "image", "audio", "video"):
        setattr(result, kind, connected._ConnectedMediaModule(result, kind))
    return result


def _fresh_bridge_component(result, backend, region_id):
    """Keep actual constructor provenance before any geometry replay.

    The result remains the same live learned owner lifetime after growth.
    Its component digest records immutable BIRTH, not whichever CURRENT
    matrix shape a later replay or training happens to reach.
    """
    if (type(result) is not UltraNativeFactoryResult or type(backend) is not UltraNativeConstruction
            or backend._result is not result or result._closed or result._closing
            or result.registry_domain._geometry_history or result.registry_domain._growth_history
            or result.registry_domain._router_geometry_history or result.registry_domain._growth_counter):
        raise ValueError("bridge birth provenance needs its exact fresh constructor lifetime before replay")
    from .ultra_native_fingerprint import ultra_native_checksum
    return UltraConnectedComponent(region_id, (region_id,), result, ultra_native_checksum((result.module,)),
        hashlib.sha256(backend.private_rng_state().numpy().tobytes()).hexdigest())


class UltraNativeConnectedForest:
    """Actual graph lifetime; parents are adopted only after successful build."""
    def __init__(self, config, parents, *, backend, bridge_region_id="connections", _geometry_restore_plan=None, _restoring_brain=None):
        parents = tuple(parents)
        if (getattr(config, "hardware_tier", None) != "ultra-workstation" or len(parents) < 1 or
                any(type(value) is not UltraNativeParent for value in parents) or
                type(backend) is not UltraNativeConstruction):
            raise ValueError("connected native construction needs explicit exact native parent custody")
        if len({value.component.region_id for value in parents}) != len(parents):
            raise ValueError("complete-state deduplication must resolve aliases before native construction")
        constructor_parents = parents
        if _geometry_restore_plan is not None:
            from .ultra_connected_restore import UltraConnectedRestorePlan
            if type(_geometry_restore_plan) is not UltraConnectedRestorePlan:
                raise ValueError("native bridge birth geometry needs exact private Complete2 custody")
            constructor_parents = _geometry_restore_plan.bridge_constructor_parents(_restoring_brain, config, parents, backend)
        elif _restoring_brain is not None:
            raise ValueError("native bridge has a source brain without typed restore custody")
        if (config.d_model != sum(value.config.d_model for value in constructor_parents) or config.idea_dim != config.d_model or
                config.vsa_dim != sum(value.config.vsa_dim for value in parents) or
                any(value.config.vocab_size != config.vocab_size or value.config.idea_dim != value.config.d_model for value in parents)):
            raise ValueError("connected native geometry must preserve all parent widths and byte vocabulary")
        self.parents, self.backend, self.bridge_result, self.domain = parents, backend, None, None
        self.root, self._lease, self._closed, self._closing, self._retired = None, None, False, False, []
        self._owners = self._recurrences = self._cortical = self._substrates = ()
        size = 65536 + sum(8192 + sum(value.numel() * value.element_size() * 3
            for head in (parent.component.root.decoder.tool_route_head, parent.component.root.decoder.action_argument_head)
            for value in head._buffers.values()) for parent in parents)
        self._lease = backend.resources.acquire(size, "Ultra connected views and exact joined route registries")
        try:
            # No original source lifetime is changed by failed bridge admission.
            self.bridge_result = backend.build(lambda: _new_bridge_source(config, constructor_parents, backend))
            bridges = self.bridge_result.module
            bridge_component = _fresh_bridge_component(self.bridge_result, backend, bridge_region_id)
            if _geometry_restore_plan is not None:
                from .ultra_native_geometry import restore_bridge_geometry_timeline
                _geometry_restore_plan.begin_bridge_geometry_restore(_restoring_brain, parents, backend, self.bridge_result)
                restore_bridge_geometry_timeline(_restoring_brain, bridges, config,
                    _geometry_restore_plan.metadata["ultra_geometry_timeline"], restore_plan=_geometry_restore_plan,
                    backend=backend, result=self.bridge_result, parents=parents)
                if config.d_model != sum(parent.config.d_model for parent in parents):
                    raise ValueError("chronological bridge replay did not reach its exact CURRENT parent axes")
            regions = tuple(_region(value, projection, config.max_seq_len, config.working_memory_slots)
                for value, projection in zip(parents, bridges.recall_projections))
            root = nn.Module()
            root.decoder = _decoder(config, regions, bridges)
            root.memory_bridge, root.idea_adapter = bridges.memory_bridge, bridges.idea_adapter
            root.router, root.liquid = bridges.router, bridges.liquid
            root.modalities = _modalities(root.decoder, bridges)
            root.memory = bridges.memory
            from .ultra_native_auxiliary import install as install_auxiliary
            for index, module in enumerate((*regions, root.decoder.tool_route_head, root.decoder.action_argument_head)):
                key = hashlib.sha256((backend.owner_id + "\0connected-activity\0" + str(index)).encode()).hexdigest()
                install_auxiliary(module, "connected-activity:" + key)
            self.root = root
            self.domain = UltraCompositeDomain(root, (*tuple(value.component for value in parents), bridge_component),
                resources=backend.resources, bridge_region_id=bridge_region_id)
            components = self.domain.components
            self._owners = tuple(owner for component in components for owner in component.result.owners)
            self._recurrences = tuple(owner for component in components for owner in component.result.recurrence_owners)
            self._cortical = tuple(region for component in components for region in component.result.cortical_regions)
            self._substrates = (root.memory, *(owner for parent in parents for owner in parent.component.result.substrate_owners))
        except BaseException as error:
            abandoned = getattr(error, "retirement_owner", None)
            if type(abandoned) is UltraCompositeDomain and abandoned is not self.domain:
                self._retired.append(_CloseRetirement(abandoned))
            try: self.close(adopted=False)
            except BaseException as cleanup:
                cleanup.retirement_owner = self
                raise cleanup from error
            raise
        self.adopted = True

    @property
    def decoder(self): return self.root.decoder
    @property
    def modalities(self): return self.root.modalities
    @property
    def module(self): return self.root
    @property
    def owners(self): return self._owners
    @property
    def recurrence_owners(self): return self._recurrences
    @property
    def cortical_regions(self): return self._cortical
    @property
    def cortical_owners(self): return tuple(region.control_owner for region in self._cortical)
    @property
    def substrate_owners(self): return self._substrates
    @property
    def registry_domain(self): return self.domain

    @property
    def memories(self):
        """Actual global and preserved graphs, never a flattened replacement."""
        return self._substrates

    def learned_checksum(self, **options):
        from .ultra_native_fingerprint import ultra_native_checksum
        return ultra_native_checksum((self.root, *self.memories[1:]), **options)

    def _refresh_under_topology(self, receipts):
        for parent in self.parents:
            if type(parent.component.result) is UltraNativeConnectedForest:
                parent.component.result._refresh_under_topology(receipts)
        revision = self.domain.mutation_revision
        try:
            return self.domain._refresh_under_topology(receipts)
        finally:
            # A post-publication metadata release failure is still a coherent
            # committed closure. Never expose new registries with stale result
            # lifetime inventories merely because cleanup requires a retry.
            if self.domain.mutation_revision != revision:
                components = self.domain.components
                self._owners = tuple(owner for component in components for owner in component.result.owners)
                self._recurrences = tuple(owner for component in components for owner in component.result.recurrence_owners)
                self._cortical = tuple(region for component in components for region in component.result.cortical_regions)
                self._substrates = (self.root.memory, *(owner for parent in self.parents for owner in parent.component.result.substrate_owners))

    def refresh_topology(self, *, cancelled=None):
        """Admit/rebind real appended owners, never invent caller quiescence."""
        from .generation_invocation import current_generation_invocation
        if self._closed or self._closing or current_generation_invocation() is not None:
            raise RuntimeError("connected topology refresh requires its live completed generation boundary")
        with ExitStack() as execution:
            receipts = {id(domain): execution.enter_context(domain._execution_gate.exclusive("topology", cancelled=cancelled))
                for domain in self.domain.domains}
            return self._refresh_under_topology(receipts)

    def close(self, *, adopted=True):
        if not self._closed:
            self._closing = True
            if self.domain is not None: self.domain.close(); self.domain = None
            if self.bridge_result is not None: self.bridge_result.close(); self.bridge_result = None
            if adopted:
                for parent in reversed(self.parents): parent.component.result.close()
            if self._lease is not None:
                self._retired.append(self._lease); self._lease = None
            self._closed = True
        while self._retired:
            try: self._retired[0].release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._retired.pop(0)


__all__ = ["UltraNativeParent", "UltraNativeConnectedForest", "UltraExchangeEdge"]
