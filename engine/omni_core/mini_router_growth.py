"""Append-only Mini spiking populations and constructor-free checkpoint evidence."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
import struct
from types import MappingProxyType

import torch

from .basic_brain_factory import BasicBrainPlan, require_basic_brain_plan
from .basic_router_layout import router_activity_specs, router_block_address, router_block_recipe, router_projection_recipes, validate_router_declaration
from .basic_ternary_layout import MAX_SAFE_INTEGER
from .mini_connected_layout import is_mini_connected_digest
from .mini_littlebit import MiniLayout, choose_layout, mini_layout_record
from .mini_paged_owner import _stream_sizes

FIELD = "routerGrowth"
FORMAT = "omni-mini-connected-router-growth"
_PREFIX = "router.growth."


@dataclass(frozen=True, slots=True)
class MiniRouterPopulationPlan:
    ordinal: int
    declaration: object
    recipes: tuple
    layouts: MappingProxyType
    sha256: str

    @property
    def activity_bytes(self):
        return sum(prod(shape) * {"F32": 4, "I64": 8}[dtype]
                   for _, dtype, shape in router_activity_specs(self.declaration))

    def wire(self):
        return {"neurons": self.declaration.neurons, "planSha256": self.sha256}


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= MAX_SAFE_INTEGER


def declare_mini_router_population(plan, ordinal, neurons):
    if type(plan) is not BasicBrainPlan or not _count(ordinal) or not _count(neurons, 1):
        raise ValueError("Mini growth population needs the actual born plan and exact append coordinates")
    require_basic_brain_plan(plan)
    base = next(item.declaration for item in plan.requests if item.kind == "router" and item.module_path == "router")
    declaration = validate_router_declaration(base._replace(module_name=_PREFIX + str(ordinal), neurons=neurons))
    incoming, outgoing = router_projection_recipes(declaration)
    recipes = incoming, outgoing._replace(weight_initial_level=0, bias_initial_level=0)
    # A new bounded rank-one population is a separately admitted operator;
    # it must never rebalance the original selected LittleBit profile.
    layouts = {recipe.qualified_name: MiniLayout(recipe.layout.rows, recipe.layout.columns, (1,)) for recipe in recipes}
    record = {"format": "omni-mini-router-packed-population", "version": 1, "originalPlanSha256": plan.record_sha256,
              "declaration": {"modulePath": declaration.module_name, "ideaDim": declaration.idea_dim,
                              "neurons": neurons, "temporal": "inherit-original-lif-and-stdp"},
              "outwardBirth": "zero-projection-and-bias",
              "packed": {name: mini_layout_record(layout) for name, layout in layouts.items()}}
    stamp = sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return MiniRouterPopulationPlan(ordinal, declaration, recipes, MappingProxyType(layouts), stamp)


def _population_record(value):
    if (type(value) is not dict or value.keys() != {"neurons", "planSha256"} or not _count(value["neurons"], 1)
            or not is_mini_connected_digest(value["planSha256"])):
        raise ValueError("Mini selected growth needs its exact new population plan")
    return value


def checked_mini_connected_router_growth(value, *, parent_roots=None):
    if (type(value) is not dict or value.keys() != {"format", "version", "regions"} or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] != 1 or type(value["regions"]) is not list
            or len(value["regions"]) < 2):
        raise ValueError("Connected Mini selected router growth has another version or owner closure")
    parents, regions = [], []
    for region in value["regions"]:
        if (type(region) is not dict or region.keys() != {"parentRootSha256", "populations"}
                or not is_mini_connected_digest(region["parentRootSha256"]) or type(region["populations"]) is not list):
            raise ValueError("Connected Mini router growth needs its original ordered regional owners")
        parents.append(region["parentRootSha256"])
        rows = [_population_record(row) for row in region["populations"]]
        if not _count(sum(row["neurons"] for row in rows)):
            raise ValueError("Connected Mini router expansion exceeds exact population accounting")
        regions.append(rows)
    if not any(regions) or parent_roots is not None and tuple(parents) != tuple(parent_roots):
        raise ValueError("Connected Mini router growth cannot select an empty or foreign regional frontier")
    return tuple(tuple(rows) for rows in regions)


def router_growth_root_record(parent_roots, populations):
    value = {"format": FORMAT, "version": 1, "regions": [
        {"parentRootSha256": parent, "populations": list(tails)}
        for parent, tails in zip(parent_roots, populations, strict=True)]}
    checked_mini_connected_router_growth(value, parent_roots=parent_roots)
    return value


def advance_mini_connected_router_growth(value, parent_roots, plans, neurons):
    """One append into the smallest verified regional population, with stable ties."""
    if (type(plans) is not tuple or type(parent_roots) is not tuple or len(plans) != len(parent_roots) or len(plans) < 2
            or not _count(neurons, 1) or any(type(plan) is not BasicBrainPlan for plan in plans)):
        raise ValueError("Connected Mini router growth needs its exact original native plans and positive append")
    old = (tuple(() for _ in plans) if value is None else checked_mini_connected_router_growth(value, parent_roots=parent_roots))
    totals = []
    for plan, populations in zip(plans, old, strict=True):
        require_basic_brain_plan(plan)
        base = next(item.declaration for item in plan.requests if item.kind == "router" and item.module_path == "router")
        for ordinal, population in enumerate(populations):
            if declare_mini_router_population(plan, ordinal, population["neurons"]).wire() != population:
                raise ValueError("Connected Mini router growth changed its original packed population plan")
        totals.append(base.neurons + sum(population["neurons"] for population in populations))
    index = min(range(len(totals)), key=totals.__getitem__)
    if not _count(totals[index] + neurons):
        raise ValueError("Connected Mini appended router exceeds exact population accounting")
    proposed = list(old)
    proposed[index] = (*old[index], declare_mini_router_population(plans[index], len(old[index]), neurons).wire())
    return router_growth_root_record(parent_roots, proposed), index


def router_population_birth_controls(plan, *, tensor_root="forest."):
    """Exact cold bytes of an appended population's initial temporal buffers."""
    if type(plan) is not MiniRouterPopulationPlan:
        raise ValueError("Mini router activity needs the actual planned population")
    result, n = {}, plan.declaration.neurons
    zero_window = bytes(min(n * 4, 65536))
    zeros = sha256()
    for first in range(0, n * 4, len(zero_window)):
        zeros.update(zero_window[:min(len(zero_window), n * 4 - first)])
    for name, dtype, _ in router_activity_specs(plan.declaration):
        checksum = (zeros.hexdigest() if dtype == "F32" else sha256(struct.pack("<q",
            n if name in ("active_prefix_neurons", "region_ends") else 0)).hexdigest())
        result[f"{tensor_root}{plan.declaration.module_name}.{name}"] = checksum
    return result


def rank_one_router_outward_effect(layout, packed, *, bias_nonzero):
    """A packed sign change at zero gain is not an executable readout change."""
    if (type(layout) is not MiniLayout or layout.ranks != (1,) or layout.scale_group != 1
            or type(bias_nonzero) is not bool or len(packed) != layout.payload_bytes):
        raise ValueError("Mini appended readout needs its exact rank-one packed layout")
    rows, columns = layout.rows * 2, layout.cols * 2  # Native f16 row/column gain sections precede signs.
    view = memoryview(packed)
    return bias_nonzero or (struct.unpack_from("<e", view, rows + columns)[0] != 0.
        and any(value != 0. for value, in struct.iter_unpack("<e", view[:rows]))
        and any(value != 0. for value, in struct.iter_unpack("<e", view[rows:rows + columns])))


def _owner_record(seal, extents):
    return (type(seal) is list and len(seal) == 2 and type(seal[0]) is int and 0 <= seal[0] < (1 << 63)
            and type(seal[1]) is list and len(seal[1]) == len(extents) and all(map(is_mini_connected_digest, seal[1])))


def checkpoint_mini_router_populations(source, populations=(), *, tensor_root="forest."):
    """Authorize only selected cold append plans; close their physical packed/activity extents."""
    if type(populations) is not tuple:
        raise ValueError("Mini checkpoint router populations must come from its selected growth descriptor")
    owners, specs, controls = source.owners, source.reader.specs, source.controls
    realized, wanted_owners, wanted_fields = [], set(), set()
    for ordinal, row in enumerate(populations):
        _population_record(row)
        planned = declare_mini_router_population(source.plan, ordinal, row["neurons"])
        if planned.wire() != row:
            raise ValueError("Mini checkpoint changed its selected packed router population plan")
        prefix = planned.declaration.module_name + "."
        tile_prefix = prefix + "synapses.blocks."
        addresses = sorted((router_block_address(planned.declaration, key.removeprefix(tile_prefix))[:2], key.removeprefix(tile_prefix))
                           for key in owners if key.startswith(tile_prefix))
        blocks = tuple(key for _, key in addresses)
        recipes = (*planned.recipes, *(router_block_recipe(planned.declaration, key) for key in blocks))
        for recipe in recipes:
            name = recipe.qualified_name
            layout = (planned.layouts[name] if name in planned.layouts else choose_layout(recipe.layout.rows, recipe.layout.columns))
            extents = _stream_sizes(layout, recipe.layout.bias)
            if not _owner_record(owners.get(name), extents):
                raise ValueError("Mini checkpoint router growth lost a selected packed or training master owner")
            wanted_owners.add(name)
            for stream, bytes_ in extents.items():
                field = tensor_root + name + ".owner." + stream
                spec = specs.get(field)
                if spec is None or spec.dtype is not torch.uint8 or spec.shape != (bytes_,) or spec.byte_count != bytes_ or field in controls:
                    raise ValueError("Mini checkpoint router growth has a foreign packed extent")
                wanted_fields.add(field)
        for tail, dtype, shape in router_activity_specs(planned.declaration):
            field = tensor_root + prefix + tail
            spec = specs.get(field)
            if (spec is None or spec.dtype is not {"F32": torch.float32, "I64": torch.int64}[dtype] or spec.shape != shape
                    or not is_mini_connected_digest(controls.get(field))):
                raise ValueError("Mini checkpoint router growth changed its exact temporal activity controls")
            if tail in ("active_prefix_neurons", "region_ends") and source.reader.tensor(field).item() != planned.declaration.neurons:
                raise ValueError("Mini checkpoint router growth changed the actual appended population frontier")
            wanted_fields.add(field)
        realized.append((planned, blocks))
    observed_owners = {name for name in owners if name.startswith(_PREFIX)}
    fields = {name for name in specs if name.startswith(tensor_root + _PREFIX)}
    if wanted_owners != observed_owners or wanted_fields != fields:
        raise ValueError("Mini checkpoint has an unselected or incomplete router population")
    return tuple(realized)
