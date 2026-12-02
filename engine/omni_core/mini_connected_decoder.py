"""One native decoder over an authenticated Mini format-9 stage.

Regional forests are loaded as components, never as independent AdaptiveBrain
sessions or samplers. The verified source snapshots stay read-only.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from weakref import WeakKeyDictionary, ref

import torch
from torch import nn

from .acceleration import acceleration_enabled
from .bounded_tensor_io import BoundedTensorFile
from .connected_regions import ConnectedModalityHub, ConnectedOmniDecoder, NativeRegion, RegionIdentity
from .mini_adaptive_application import mini_born_plan
from .mini_application_checkpoint import _read_mini_application_selection
from .mini_connected_layout import validate_mini_connected_architecture
from .mini_connected_links import MiniConnectedLinks, _BANKS, _require_link_bank_graph
from .mini_connected_memory import attach_mini_connected_memory
from .mini_connected_sources import _record, _retained_expert_count, verify_mini_connected_sources
from .mini_native_host_checkpoint import load_mini_host
from .native_core_paging import NativeCorePager, current_native_core_pager
from .offload import ResourcePolicy
from .working_attention_paging import PagedTensorSequence, WorkingAttentionPager


@dataclass(frozen=True, slots=True)
class _RegionalOverlay:
    source_sha256: str
    core: Path
    activity: Path
    core_identity: tuple
    activity_identity: tuple


_REGIONAL_HOSTS = WeakKeyDictionary()
_RETAINED_EXPERT_COUNTS = WeakKeyDictionary()
_RETAINED_DEPTHS = WeakKeyDictionary()
_MOUNTED_CONTROLLERS = WeakKeyDictionary()


def require_mini_connected_hosts(decoder, links, descriptor, *, _growth_token=None):
    binding = _REGIONAL_HOSTS.get(decoder) if type(decoder) is MiniConnectedDecoder else None
    if binding is None or binding[:2] != (descriptor["sha256"], links):
        raise ValueError("Mini connected checkpoint needs its actual issued decoder and link bank")
    if (getattr(decoder, "_unpublished_regional_growth", None) is not _growth_token
            or getattr(decoder, "_failed_regional_growth_retirement", False)):
        raise ValueError("Connected Mini cannot select an unpublished regional expert cohort")
    hosts = binding[2]
    if len(decoder.regions) != len(hosts) or any(
            region.decoder is not host.forest.decoder or region.modalities is not host.forest.modalities
            or region.router is not host.forest.router or region.memory_bridge is not host.forest.memory_bridge
            or region.idea_adapter is not host.forest.idea_adapter or region.liquid is not host.forest.liquid
            for region, host in zip(decoder.regions, hosts, strict=True)):
        raise ValueError("Mini connected decoder replaced an original regional host")
    return hosts


def retained_mini_connected_expert_counts(decoder, links, descriptor, *, _growth_token=None):
    hosts = require_mini_connected_hosts(decoder, links, descriptor, _growth_token=_growth_token)
    retained = _RETAINED_EXPERT_COUNTS.get(decoder)
    if retained is None or len(retained) != len(hosts):
        raise ValueError("Connected Mini lost its authenticated retained expert counts")
    return retained


def retained_mini_connected_depths(decoder, links, descriptor, *, _growth_token=None):
    hosts = require_mini_connected_hosts(decoder, links, descriptor, _growth_token=_growth_token)
    depths = _RETAINED_DEPTHS.get(decoder)
    if depths is None or len(depths) != len(hosts):
        raise ValueError("Connected Mini lost its authenticated retained depths")
    return depths


def require_mini_connected_selected_router_growth(decoder, links, descriptor, selection, *, _growth_token=None):
    from .mini_native_router import mini_router_growth_rows
    from .mini_router_growth import checked_mini_connected_router_growth

    hosts = require_mini_connected_hosts(decoder, links, descriptor, _growth_token=_growth_token)
    expected = (tuple(() for _ in hosts) if selection is None else checked_mini_connected_router_growth(selection,
        parent_roots=tuple(row["rootSha256"] for row in descriptor["regions"])))
    actual = tuple(mini_router_growth_rows(host.forest.router) for host in hosts)
    if expected != actual:
        raise ValueError("Connected Mini cannot publish an unselected router population")


def bind_mini_connected_depth_controller(brain, mount):
    decoder = brain.decoder
    if (type(decoder) is not MiniConnectedDecoder or decoder in _MOUNTED_CONTROLLERS
            or brain._mini_connected_mount is not mount or mount.checkpoint.decoder is not decoder):
        raise ValueError("Connected Mini depth requires its original live Worker mount")
    _MOUNTED_CONTROLLERS[decoder] = ref(brain)


class _MiniConnectedRegion(NativeRegion):
    def __init__(self, identity, config, host, liquid, recall):
        # Attach only real loaded owners. NativeRegion.__init__ would build
        # new ordinary matrices and lose the source's Mini ownership proofs.
        nn.Module.__init__(self)
        self.identity, self.config = identity, config
        for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
            self.add_module(name, getattr(host.forest, name))
        self.register_buffer("liquid_state", liquid)
        self.recall_projection = recall
        object.__setattr__(self, "_learn_memory", None)
        self.attach_recall(lambda cue: host.memory.recall_vector(cue, record_activity=False)[0])

    def _recurrent_rows(self, previous):
        # Mini's sparse recurrence instance owns the original packed factors
        # and exposes the same vector operation through its native forward.
        if torch.is_grad_enabled():
            from .mini_connected_learning import read_joined_mini_recurrence
            return read_joined_mini_recurrence(self, previous)
        return torch.stack([self.router.synapses(row) for row in previous])

    def _condition_router_neurons(self):
        return self.router.total_neurons

    def _initial_router_membrane(self, neural):
        from .mini_native_router import mini_router_populations

        if self.router.total_neurons == self.router.neurons:
            return super()._initial_router_membrane(neural)
        return torch.cat([population.population.membrane.to(neural).expand(neural.shape[0], -1)
                          for population in mini_router_populations(self.router)], dim=-1)

    def _condition_router(self, value, controls, membrane, previous):
        from .mini_native_router import mini_router_populations

        if self.router.total_neurons == self.router.neurons:
            return super()._condition_router(value, controls, membrane, previous)
        populations = mini_router_populations(self.router)
        widths = tuple(population.neurons for population in populations)
        before, previous_spikes = membrane.split(widths, -1), previous.split(widths, -1)
        routed, next_base, base_spikes = super()._condition_router(value, controls, before[0], previous_spikes[0])
        next_membrane, next_spikes = [next_base], [base_spikes]
        for population, prior, last in zip(populations[1:], before[1:], previous_spikes[1:], strict=True):
            projected = population.input_projection(value).sigmoid()
            if torch.is_grad_enabled():
                from .mini_connected_learning import read_joined_mini_recurrence
                recurrent = read_joined_mini_recurrence(self, last, router=population)
            else:
                recurrent = torch.stack([population.synapses(row) for row in last])
            current = projected + .35 * recurrent
            activity = prior * population.population.leak + current
            threshold = torch.clamp(population.population.threshold + controls["threshold_offset"], min=.05).unsqueeze(-1)
            hard = (activity >= threshold).to(value)
            next_membrane.append(activity - hard * threshold)
            next_spikes.append(hard.detach())
            soft = torch.sigmoid((current - threshold) * 8.)
            residual = .25 * population.output_projection(hard + soft - soft.detach()).tanh()
            if torch.is_grad_enabled() or bool(torch.count_nonzero(residual)):
                routed = routed + residual
        return routed, torch.cat(next_membrane, -1), torch.cat(next_spikes, -1)


class MiniConnectedDecoder(ConnectedOmniDecoder):
    _mini_connected_cached_gpu = True

    def _forward_window_bytes(self, batch, tokens, element_bytes=4):
        original = super()._forward_window_bytes(batch, tokens, element_bytes)
        appended = sum(region.router.total_neurons - region.router.neurons for region in self.regions)
        return original + batch * tokens * appended * 128

    def _forward_bounded(self, input_ids, memory_bias=None, labels=None, use_global_workspace=None, attention_mask=None):
        forward = super()._forward_bounded
        if use_global_workspace is True and labels is None and attention_mask is None and acceleration_enabled():
            from .mini_connected_metal_acceleration import _ROUTING_FORWARD

            route = _ROUTING_FORWARD.get()
            if route is not None:
                return route(self, input_ids, memory_bias, lambda: forward(input_ids, memory_bias, None, True, None))
        return forward(input_ids, memory_bias, labels, use_global_workspace, attention_mask)

    def _forward_cached_region(self, index, depth, hidden, cache):
        root = self._working_pager()
        if root is None or getattr(root.resource_policy, "_retained_kv_drive_placement", False) is not True:
            return super()._forward_cached_region(index, depth, hidden, cache)
        leaf = self.regions[index].decoder.working_attention_pager
        if type(leaf) is not WorkingAttentionPager or leaf.compute_device.type != "cpu" or leaf.resource_policy is not root.resource_policy:
            raise ValueError("Connected Mini retained KV lost its original regional pager")
        if cache is not None:
            if (type(cache.key) is not PagedTensorSequence or type(cache.value) is not PagedTensorSequence
                    or cache.key.pager is not cache.value.pager or cache.key.pager not in (root, leaf)):
                raise ValueError("Connected Mini cannot move a retained attention pair to a different owner")
            if cache.key.pager is root:
                # Older paused turns may retain root-owned pages. Continue
                # under that owner instead of rebinding a saved cursor.
                return super()._forward_cached_region(index, depth, hidden, cache)
        with root.activate_owned_child(leaf):
            return super()._forward_cached_region(index, depth, hidden, cache)

    def grow_expert(self, prototype=None):
        raise RuntimeError("Connected Mini expert growth needs its original regional lease and publication witness")

    def grow_depth(self, add_layers):
        from .mini_connected_growth import grow_mounted_mini_connected_depth

        controller = _MOUNTED_CONTROLLERS.get(self) if type(self) is MiniConnectedDecoder else None
        brain = None if controller is None else controller()
        if brain is None or brain.decoder is not self:
            raise ValueError("Connected Mini depth requires its original live Worker mount")
        return grow_mounted_mini_connected_depth(brain, add_layers)

    def restore_layout(self, layout):
        # Never recreate a native expert through the base ternary decoder or
        # drop current regional owner streams based on unsealed layout DATA.
        if layout != self.layout():
            raise ValueError("Connected Mini layout changes require the actual selected regional checkpoint")

    def close(self):
        # The caller supplied and retains the joint working pager and link
        # bank. Retire only the private regional components acquired here.
        if getattr(self, "_unpublished_regional_growth", None) is not None:
            raise RuntimeError("Connected Mini cannot close a borrowed regional growth candidate")
        from .mini_connected_cuda_acceleration import close_joined_cuda
        from .mini_connected_metal_acceleration import close_joined_metal
        from .mini_optional_acceleration import close_optional_runner
        from .mini_vulkan_acceleration import close_connected_vulkan
        close_joined_cuda(self)
        close_joined_metal(self)
        close_optional_runner(self)
        close_connected_vulkan(self)
        self._regional_lifetime.close()


def _make_regional_working_pager(location, working, count, index, region_scratch_bytes, region_resident_bytes=()):
    if region_scratch_bytes and (len(region_scratch_bytes) != count or working.scratch_budget_bytes != 0
            or not working.resource_policy._retained_kv_drive_placement):
        raise ValueError("Connected Mini KV scratch cannot cross the original regional owner map")
    scratch = region_scratch_bytes[index] if region_scratch_bytes else working.scratch_budget_bytes
    resident = region_resident_bytes[index] if region_resident_bytes else working.resident_budget_bytes // count
    return WorkingAttentionPager(location / "context", resident_budget_bytes=resident,
        scratch_budget_bytes=scratch, device_tile_budget_bytes=working.device_tile_budget_bytes,
        page_tokens=working.page_tokens, resource_policy=working.resource_policy,
        retained_kv_spill_only=bool(region_scratch_bytes and scratch))


def _joined_mini_config(regions):
    width = sum(region.config.d_model for region in regions)
    first_mode = regions[0].config.working_memory_mode
    return replace(regions[0].config, native_architecture=None, d_model=width, idea_dim=width,
        vsa_dim=sum(region.config.vsa_dim for region in regions), max_seq_len=min(region.config.max_seq_len for region in regions),
        working_memory_slots=sum(region.config.working_memory_slots for region in regions),
        working_memory_mode="auto" if first_mode == "extended" else first_mode, extended_working_memory=False)


def load_mini_connected_decoder(stage, architecture, links, working, scratch_directory, *, cancelled=None, _overlays=(),
                                _expert_growth=None, _depth_growth=None, _router_growth=None, _region_scratch_bytes=(),
                                _region_cpu_hot_bytes=(), _region_resident_bytes=()):
    from .mini_connected_depth_growth_state import mini_connected_depth_frontier
    from .mini_connected_expert_growth_state import checked_mini_connected_expert_growth
    from .mini_router_growth import checked_mini_connected_router_growth

    descriptor = validate_mini_connected_architecture(architecture)
    parent_roots = tuple(row["rootSha256"] for row in descriptor["regions"])
    growth = (None if _expert_growth is None else checked_mini_connected_expert_growth(
        _expert_growth, parent_roots=parent_roots))
    populations = (tuple(() for _ in parent_roots) if _router_growth is None else
                   checked_mini_connected_router_growth(_router_growth, parent_roots=parent_roots))
    if (type(links) is not MiniConnectedLinks or links.descriptor_sha256 != descriptor["sha256"]
            or type(working) is not WorkingAttentionPager or current_native_core_pager() is not None):
        raise ValueError("Mini connected decoder needs its issued links and one joint working pager")
    source_root = Path(stage).resolve()
    binding = _BANKS.get(links)
    if binding is None or binding.stage != source_root or binding.descriptor_sha256 != descriptor["sha256"]:
        raise ValueError("Mini connected decoder cannot borrow a different stage's link bank")
    link_pager = binding.pager
    policy = link_pager.shared_resource_policy
    if type(policy) is not ResourcePolicy or working.resource_policy is not policy:
        raise ValueError("Mini connected decoder links and regions must use one admitted resource policy")
    with link_pager._lock:
        _require_link_bank_graph(links, binding)
    paths = verify_mini_connected_sources(stage, descriptor["sha256"], policy=policy, cancelled=cancelled)
    if (type(_region_cpu_hot_bytes) is not tuple or _region_cpu_hot_bytes and
            (len(_region_cpu_hot_bytes) != len(paths)
             or any(type(n) is not int or not 0 < n < (1 << 53) for n in _region_cpu_hot_bytes)
             or sum(_region_cpu_hot_bytes) > link_pager.cpu_hot_bytes)):
        raise ValueError("Mini connected decoder needs its selected regional CPU weight budgets")
    regional_hot = _region_cpu_hot_bytes or (link_pager.cpu_hot_bytes // len(paths),) * len(paths)
    if (type(_region_resident_bytes) is not tuple or _region_resident_bytes and
            (len(_region_resident_bytes) != len(paths)
             or any(type(n) is not int or not 0 < n < (1 << 53) for n in _region_resident_bytes)
             or sum(_region_resident_bytes) > working.resident_budget_bytes)):
        raise ValueError("Mini connected decoder needs its selected regional resident context budgets")
    if (_overlays and (type(_overlays) is not tuple or len(_overlays) != len(paths)
            or any(type(overlay) is not _RegionalOverlay or overlay.source_sha256 != role["rootSha256"]
                for overlay, role in zip(_overlays, descriptor["regions"], strict=True)))):
        raise ValueError("Mini connected overlays must describe their exact immutable regions")
    if (growth is not None or _depth_growth is not None or _router_growth is not None) and not _overlays:
        raise ValueError("Connected Mini growth requires the selected regional overlays")
    scratch = Path(scratch_directory).resolve()
    if scratch.is_relative_to(source_root) or source_root.is_relative_to(scratch):
        raise ValueError("Mini connected regional allocations cannot overlap preserved source files")
    source_rows, retained_counts, retained_depths = [], [], []
    for index, (engine, ownership) in enumerate(zip(paths, descriptor["regions"], strict=True)):
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini connected region load stopped")
        with _record(engine, "brain.json", policy) as (saved, root_sha):
            if root_sha != ownership["rootSha256"]:
                raise ValueError("Mini connected regional Root changed after stage verification")
            config, core, generation, _ = _read_mini_application_selection(engine, saved)
            if (saved["brain_id"] != ownership["sourceId"] or config.native_architecture["sha256"] != ownership["nativeArchitectureSha256"]
                    or generation["contentSha256"] != ownership["stateGeneration"]):
                raise ValueError("Mini connected region changed its actual selected host")
            retained_experts = _retained_expert_count(saved)
            if growth is not None and growth.retained_counts[index] != retained_experts:
                raise ValueError("Connected Mini expert growth changed its actual retained ancestor cohort")
            retained_counts.append(retained_experts)
            retained_depths.append(config.n_layers)
            source_rows.append((config, core, generation["roles"]["plasticity"]["path"]))
    depths = mini_connected_depth_frontier(_depth_growth, parent_roots, tuple(retained_depths),
        grouped=bool(descriptor.get("inheritedModalitySelectors")))
    scratch.mkdir(parents=False, exist_ok=False)
    regions, hosts = [], []
    with ExitStack() as lifetime:
        for index, (engine, ownership, recall, source) in enumerate(zip(paths, descriptor["regions"], links.recall, source_rows, strict=True)):
            if cancelled is not None and cancelled():
                raise InterruptedError("Mini connected region load stopped")
            config, core, role_path = source
            location = scratch / str(index)
            location.mkdir()
            regional_pager = NativeCorePager(location / "weights", cpu_hot_bytes=regional_hot[index],
                accelerator_hot_bytes=0, resource_policy=policy, reserve_disk=policy.require_disk)
            regional_working = None
            try:
                regional_working = _make_regional_working_pager(location, working, len(paths), index, _region_scratch_bytes,
                    _region_resident_bytes)
                host = load_mini_host(mini_born_plan(config), regional_pager, regional_working,
                    _overlays[index].core if _overlays else core,
                    expected_identity=_overlays[index].core_identity if _overlays else None,
                    expected_expert_count=retained_counts[index] if growth is None else growth.current_counts[index],
                    runtime_profile=config.native_architecture["runtimeProfile"], _selected_depth=depths[index],
                    _selected_router=populations[index])
            except BaseException:
                try:
                    if regional_working is not None:
                        regional_working.close()
                finally:
                    regional_pager.close()
                raise
            lifetime.callback(host.close)
            activity = _overlays[index].activity if _overlays else engine / "state" / role_path
            with policy.reserve_ram(activity.stat().st_size + 65536, "Mini connected saved regional activity"):
                tensors = BoundedTensorFile(activity)
                if _overlays and tensors._identity != _overlays[index].activity_identity:
                    raise ValueError("Mini connected regional checkpoint changed after verification")
                liquid = tensors.tensor("state.liquid")
            if liquid.dtype is not torch.float32 or tuple(liquid.shape) != (1, config.idea_dim) or not bool(torch.isfinite(liquid).all()):
                raise ValueError("Mini connected region has invalid original liquid activity")
            identity = RegionIdentity(f"mini-region-{index}", ownership["sourceId"], ownership["stateGeneration"])
            regions.append(_MiniConnectedRegion(identity, config, host, liquid, recall))
            hosts.append(host)
        # Extended describes this retained format-8 owner only. It is not
        # an authority to change the joined format-9 runtime selection.
        root = _joined_mini_config(regions)
        with link_pager._lock, link_pager.construction():
            _require_link_bank_graph(links, binding)
            decoder = MiniConnectedDecoder(root, regions, _mini_links=links).eval()
            decoder.working_attention_pager = working  # Leaves retain their original issued pagers.
            decoder.mini_descriptor_sha256 = descriptor["sha256"]
            # The hub borrows this decoder and the bank's selector. Keep it
            # a separate root, not a second registered decoder owner path.
            object.__setattr__(decoder, "modalities", ConnectedModalityHub(decoder, _mini_links=links).eval())
        attach_mini_connected_memory(decoder, descriptor, tuple(hosts))
        _REGIONAL_HOSTS[decoder] = descriptor["sha256"], links, tuple(hosts)
        _RETAINED_EXPERT_COUNTS[decoder] = tuple(retained_counts)
        _RETAINED_DEPTHS[decoder] = tuple(retained_depths)
        decoder._regional_lifetime = lifetime.pop_all()
        return decoder
