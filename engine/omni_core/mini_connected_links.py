"""Live LittleBit operators for a verified format-9 region topology.

Only the new links are allocated here. The original region snapshots remain
immutable, and this bank is not a public runnable connected brain by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import struct
from weakref import WeakKeyDictionary, ref

import torch
from torch import nn

from .connected_regions import RegionExchange
from .mini_connected_layout import mini_connected_connection_roles, validate_mini_connected_architecture
from .mini_connected_sources import verify_mini_connected_sources
from .mini_littlebit import choose_layout
from .mini_native_linear import MiniNativeLinear, _KEY as _LINEAR_CONSTRUCTION
from .mini_paged_owner import MiniPagedProjection, _CHECKPOINT_LOAD, _stream_sizes
from .mini_projection_birth import MiniProjectionBirthRecipe, initialize_mini_projection
from .native_core_paging import NativeCorePager, current_native_core_pager
from .offload import ResourcePolicy


_ISSUER = object()
_BANKS = WeakKeyDictionary()
_EXCHANGES = {"action-argument": "argument_exchange", "workspace": "workspace_exchange",
              "cortical": "cortical_exchange"}


@dataclass(frozen=True)
class _LinkBinding:
    pager: NativeCorePager
    stage: Path
    descriptor_sha256: str
    widths: tuple
    views: tuple
    modality_route: nn.Module


class _MiniRegionExchange(RegionExchange):
    def __init__(self, widths, bridges):
        # Use the original ordered exchange and alignment objective without
        # running its ternary allocator or qualifying its legacy fused route.
        nn.Module.__init__(self)
        self.widths = widths
        self.bridges = nn.ModuleDict(bridges)


class _MiniGroupedModalitySelector(nn.Module):
    """Evaluate each original learned selector on its exact region span.

    The bank owns every projection. This view must not register another
    copy of those parameter owners in the decoder's modality hub.
    """
    def __init__(self, joint, widths, groups, inherited):
        super().__init__()
        self._joint = ref(joint)
        offsets = [0]
        for width in widths:
            offsets.append(offsets[-1] + width)
        self.in_features, self.out_features = offsets[-1], len(widths)
        records = []
        for group, projection in zip(groups, inherited, strict=True):
            first, last = group["firstRegion"], group["firstRegion"] + group["regionCount"]
            records.append((first, last, offsets[first], offsets[last], ref(projection)))
        self._groups = tuple(records)

    def forward(self, value):
        joint = self._joint()
        if joint is None or value.shape[-1] != self.in_features:
            raise ValueError("Connected Mini grouped modality route lost its exact joined feature layout")
        scores = joint(value)
        for first, last, start, stop, reference in self._groups:
            projection = reference()
            if projection is None:
                raise RuntimeError("Connected Mini grouped modality route lost its original learned owner")
            inherited = projection(value[..., start:stop])
            scores = torch.cat((scores[..., :first], scores[..., first:last] + inherited, scores[..., last:]), dim=-1)
        return scores


class MiniConnectedLinks(nn.Module):
    def __init__(self, issuer, descriptor, operators):
        if issuer is not _ISSUER:
            raise TypeError("Mini connected links need a verified source and pager issuance")
        super().__init__()
        self.descriptor_sha256 = descriptor["sha256"]
        self.widths = tuple(region["dModel"] for region in descriptor["regions"])
        self.recall = nn.ModuleList(operators["regional-recall"].values())
        self.argument_exchange = _MiniRegionExchange(self.widths, operators["action-argument"])
        self.workspace_exchange = _MiniRegionExchange(self.widths, operators["workspace"])
        self.cortical_exchange = _MiniRegionExchange(self.widths, operators["cortical"])
        self.modality_selector = operators["modality-selector"]["modality_selector"]
        groups = descriptor.get("inheritedModalitySelectors", ())
        if groups:
            inherited = tuple(operators["modality-selector"][str(index)] for index, _ in enumerate(groups))
            self.inherited_modality_selectors = nn.ModuleList(inherited)
            self._modality_route = _MiniGroupedModalitySelector(self.modality_selector, self.widths, groups, inherited)

    @property
    def modality_route(self):
        return self._modality_route if hasattr(self, "_modality_route") else self.modality_selector

    def modality_views(self):
        return (self.modality_selector, *getattr(self, "inherited_modality_selectors", ()))

    def link_views(self):
        return (*self.recall, *self.argument_exchange.bridges.values(),
                *self.workspace_exchange.bridges.values(), *self.cortical_exchange.bridges.values())

    def connection_views(self):
        return (*self.link_views(), *self.modality_views())


def _selected_link_descriptor(stage, architecture, pager, *, cancelled=None):
    descriptor = validate_mini_connected_architecture(architecture)
    if (type(pager) is not NativeCorePager or type(pager.shared_resource_policy) is not ResourcePolicy
            or current_native_core_pager() is not None or pager._closed):
        raise TypeError("Mini connected links require an unborrowed owning native pager and resource policy")
    verify_mini_connected_sources(stage, descriptor["sha256"], policy=pager.shared_resource_policy, cancelled=cancelled)
    return descriptor


def _link_path(role):
    if role["kind"] == "regional-recall":
        return f"recall.{role['target']}"
    if role["kind"] == "modality-selector":
        return "modality_selector" if role["name"] == "modalities.selector" else "inherited_modality_selectors." + role["name"].rsplit(".", 1)[1]
    return f"{_EXCHANGES[role['kind']]}.bridges.{role['name'].rsplit('.', 1)[1]}"


def _link_layout(role):
    layout = choose_layout(role["rows"], role["columns"])
    packed_bytes = layout.payload_bytes + (2 * layout.rows if role["bias"] else 0)
    if list(layout.ranks) != role["ranks"] or packed_bytes != role["payloadBytes"]:
        raise ValueError("Mini link construction changed its admitted packed layout")
    return layout


def _allocate_link_bank(descriptor, pager, *, deferred, cancelled):
    """The selected caller owns the surrounding NativeCorePager transaction."""
    if current_native_core_pager() is not pager or pager._closed:
        raise RuntimeError("Mini link allocation lost its native pager construction scope")
    roles = mini_connected_connection_roles(descriptor)
    names = {role["name"] for role in roles}
    if any(owner.name in names for owner in pager._owners.values()):
        raise ValueError("Mini connection construction cannot reuse another owner's link path")
    operators = {kind: {} for kind in ("regional-recall", "action-argument", "workspace", "cortical", "modality-selector")}
    for role in roles:
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini connected link construction stopped")
        name, rows, cols, bias = role["name"], role["rows"], role["columns"], role["bias"]
        layout = _link_layout(role)
        if deferred:
            owner = MiniPagedProjection(pager, name=name, layout=layout, has_bias=bias, _loading=_CHECKPOINT_LOAD)
        else:
            encoded = (descriptor["sha256"] + "\0" + name).encode()
            seed = int.from_bytes(sha256(encoded).digest()[:8], "little") & ((1 << 53) - 1)
            scale_bits = struct.unpack("<H", struct.pack("<e", math.sqrt(3.0 / (rows + cols))))[0]
            initial = 0 if role["initialization"] == "littlebit-zero-v1" else None
            recipe = MiniProjectionBirthRecipe(name, rows, cols, bias, scale_bits, initial, 0 if bias else None, seed)
            with initialize_mini_projection(recipe, reserve_ram=pager.shared_resource_policy.reserve_ram) as streams:
                owner = MiniPagedProjection(pager, name=name, layout=layout, has_bias=bias, streams=streams)
        layer = MiniNativeLinear(_LINEAR_CONSTRUCTION, owner, pager, (cols, rows, bias))
        operators[role["kind"]][_link_path(role).rsplit(".", 1)[-1]] = layer
    return MiniConnectedLinks(_ISSUER, descriptor, operators).eval()


def _require_link_bank_graph(links, binding):
    pager = binding.pager
    if (pager._closed or links.descriptor_sha256 != binding.descriptor_sha256 or links.widths != binding.widths
            or tuple(links.parameters()) or not binding.views or links.modality_route is not binding.modality_route):
        raise ValueError("Mini connected link bank lost its original descriptor and pager")
    owners, expected = [], set()
    for path, view, owner, name, layout, bias in binding.views:
        record = pager._owners.get(owner)
        if (links.get_submodule(path) is not view or type(view) is not MiniNativeLinear or view.owner is not owner
                or view._pager is not pager or view.has_bias is not bias
                or (view.in_features, view.out_features) != (layout.cols, layout.rows)
                or type(owner) is not MiniPagedProjection or owner._name != name or owner.layout != layout
                or owner._has_bias is not bias or owner._sizes != _stream_sizes(layout, bias)
                or owner._pager is not pager or owner._native_core_pager is not pager
                or record is None or record.name != name or not record.loaded or owner._publication is None):
            raise ValueError("Mini connected link bank lost an original role or loaded LittleBit owner")
        owners.append(owner)
        expected.update(f"{path}.owner.{name}" for name in owner._sizes)
    if len(set(owners)) != len(owners) or set(links.state_dict(keep_vars=True)) != expected:
        raise ValueError("Mini connected link bank has another exact learned stream census")
    return tuple(owners)


def _issue_link_bank(links, stage, descriptor, pager):
    views = []
    for role in mini_connected_connection_roles(descriptor):
        path = _link_path(role)
        view = links.get_submodule(path)
        views.append((path, view, view.owner, role["name"], _link_layout(role), role["bias"]))
    binding = _LinkBinding(pager, Path(stage).resolve(), descriptor["sha256"],
                           tuple(region["dModel"] for region in descriptor["regions"]), tuple(views), links.modality_route)
    _require_link_bank_graph(links, binding)
    _BANKS[links] = binding
    return links


def construct_mini_connected_links(stage, architecture, pager, *, cancelled=None):
    """Construct only the canonical directed links of checked staged parents."""
    descriptor = _selected_link_descriptor(stage, architecture, pager, cancelled=cancelled)
    with pager._lock, pager.construction():
        links = _allocate_link_bank(descriptor, pager, deferred=False, cancelled=cancelled)
        return _issue_link_bank(links, stage, descriptor, pager)
