"""Append-only Mini decoder cohorts: geometry and byte census, no owner grant."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from .basic_brain_factory import BasicBrainOwnerRecipe, BasicBrainPlan, BasicBrainRequest, require_basic_brain_plan
from .basic_brain_growth_layout import BasicBrainGrowthEntry, basic_growth_entry_recipe
from .basic_ternary_layout import MAX_SAFE_INTEGER
from .mini_littlebit import MiniLayout
from .mini_littlebit_state import _shapes
from .mini_native_architecture import (FRESH_RUNTIME_PROFILES, POOLED_RUNTIME_PROFILE, RUNTIME_PROFILE,
    TRANSFORMER_010_RUNTIME_PROFILE, TRANSFORMER_BPWS, _transformer_layouts, mini_factor_layouts)


@dataclass(frozen=True, slots=True)
class MiniGrowthOwnerData:
    """The existing logical constructor request and its Mini, not Basic, storage."""

    request: BasicBrainRequest
    recipe: BasicBrainOwnerRecipe
    layout: MiniLayout | None  # None is only the original direct FP16 RMS correction.
    packed_bytes: int
    master_bytes: int


@dataclass(frozen=True, slots=True)
class _MiniDecoderCohort:
    index: int
    birth_plan_sha256: str
    runtime_profile: str  # The original checkpoint's profile, never a reseal.
    owners: tuple[MiniGrowthOwnerData, ...]
    logical_weights: int
    reference_budget_bytes: int
    minimum_payload_bytes: int

    @property
    def artifact_payload_bytes(self) -> int:
        return sum(owner.packed_bytes for owner in self.owners)

    @property
    def training_master_bytes(self) -> int:
        return sum(owner.master_bytes for owner in self.owners)

    @property
    def overhead_bytes(self) -> int:
        return max(0, self.artifact_payload_bytes - self.reference_budget_bytes)


class MiniExpertCohort(_MiniDecoderCohort):
    __slots__ = ()


class MiniDepthCohort(_MiniDecoderCohort):
    __slots__ = ()


def declare_mini_expert_cohort(born_plan: BasicBrainPlan, *, runtime_profile: str, index: int) -> MiniExpertCohort:
    """Price only a new expert; never revisit an existing factor's selected rank.

    The receiving owner must authenticate the actual current frontier and
    admit constructor/checkpoint scratch separately. This is not a mutation
    authorization or an initializer for a saved expert.
    """
    require_basic_brain_plan(born_plan)
    if type(index) is not int or not 0 <= index < MAX_SAFE_INTEGER:
        raise ValueError("Mini expert growth needs an exact append frontier")
    if type(runtime_profile) is not str or runtime_profile not in FRESH_RUNTIME_PROFILES:
        raise ValueError("Mini expert growth needs its original LittleBit checkpoint profile")
    entry = BasicBrainGrowthEntry("expert", index, 1, born_plan.config.max_seq_len)
    requests, recipes, controls = basic_growth_entry_recipe(born_plan, entry)
    if (controls or tuple(request.kind for request in requests) != ("rms", "linear", "linear", "linear")
            or len(recipes) != 4 or any(recipe.declaration.layout.bias for recipe in recipes)
            or tuple(recipe.weight_initial_level for recipe in recipes) != (0, None, 0, None)):
        raise ValueError("Mini expert growth needs the exact unbiased RMS/up/zero-outward/route recipe")
    return _declare_cohort(MiniExpertCohort, born_plan, runtime_profile, index, requests, recipes)


def declare_mini_depth_cohort(born_plan: BasicBrainPlan, *, runtime_profile: str, index: int) -> MiniDepthCohort:
    require_basic_brain_plan(born_plan)
    if type(index) is not int or not born_plan.config.n_layers <= index < MAX_SAFE_INTEGER:
        raise ValueError("Mini depth growth cannot replace a born block")
    if type(runtime_profile) is not str or runtime_profile not in FRESH_RUNTIME_PROFILES:
        raise ValueError("Mini depth growth needs its original LittleBit checkpoint profile")
    requests, recipes, _ = basic_growth_entry_recipe(born_plan,
        BasicBrainGrowthEntry("depth", index, 1, born_plan.config.max_seq_len))
    if (tuple(request.kind for request in requests) != ("rms", "linear", "linear", "rms", "linear", "linear")
            or len(recipes) != 6 or any(recipe.declaration.layout.bias for recipe in recipes)
            or tuple(recipe.weight_initial_level for recipe in recipes) != (0, None, 0, 0, None, 0)):
        raise ValueError("Mini depth growth needs the exact Basic zero-residual block recipe")
    return _declare_cohort(MiniDepthCohort, born_plan, runtime_profile, index, requests, recipes)


def _declare_cohort(kind, born_plan, runtime_profile, index, requests, recipes):
    fragment = {"views": [{"kind": request.kind, "modulePath": request.module_path} for request in requests],
                "owners": [{"qualifiedName": owner.declaration.qualified_name, "rows": owner.declaration.layout.rows,
                            "columns": owner.declaration.layout.columns, "bias": False} for owner in recipes]}
    norm = sum(recipe.declaration.layout.logical_parameters for request, recipe in zip(requests, recipes, strict=True)
               if request.kind == "rms")
    logical = sum(recipe.declaration.layout.logical_parameters for recipe in recipes)
    if not 0 < logical <= MAX_SAFE_INTEGER:
        raise ValueError("Mini decoder growth exceeds exact logical weight accounting")
    reference = 3 * logical // 80
    minimum_layouts = {}
    for request, owner in zip(requests, fragment["owners"], strict=True):
        if request.kind == "rms":
            continue
        rows, columns = owner["rows"], owner["columns"]
        minimum_layouts[owner["qualifiedName"]] = MiniLayout(rows, columns, (min(8, rows, columns),))
    minimum = 2 * norm + sum(layout.payload_bytes for layout in minimum_layouts.values())
    transformer = kind is MiniDepthCohort and runtime_profile in TRANSFORMER_BPWS
    if transformer:
        # Each new block spends only its own transformer budget. It cannot
        # change previously published ranks to rebalance the original pool.
        numerator, denominator = TRANSFORMER_BPWS[runtime_profile]
        reference = numerator * (logical - norm) // (8 * denominator)
        layouts = _transformer_layouts(minimum_layouts, runtime_profile)
        floor = (MiniLayout(layout.rows, layout.cols, (min(8, layout.rows, layout.cols),), 4)
                 if runtime_profile == TRANSFORMER_010_RUNTIME_PROFILE
                 else MiniLayout(layout.rows, layout.cols, (1, 1)) for layout in layouts.values())
        minimum = 2 * norm + sum(layout.payload_bytes for layout in floor)
    elif minimum <= reference:
        layouts = mini_factor_layouts(fragment, POOLED_RUNTIME_PROFILE)
    elif runtime_profile == RUNTIME_PROFILE:
        layouts = minimum_layouts  # Preserve only the measured legacy minimum; never add optional ranks here.
    else:
        raise ValueError(f"Mini decoder minimum payload {minimum} exceeds its pooled 0.30 BPW budget {reference}")
    if tuple(layouts) != tuple(minimum_layouts):
        raise ValueError("Mini decoder growth changed its ordered factor owner census")

    owners = []
    for request, recipe in zip(requests, recipes, strict=True):
        layout = layouts.get(recipe.declaration.qualified_name)
        if layout is None:
            values = recipe.declaration.layout.logical_parameters
            owners.append(MiniGrowthOwnerData(request, recipe, None, 2 * values, 4 * values))
        else:
            owners.append(MiniGrowthOwnerData(request, recipe, layout, layout.payload_bytes,
                                              4 * sum(prod(shape) for shape in _shapes(layout, False))))
    result = kind(index, born_plan.record_sha256, runtime_profile, tuple(owners), logical, reference, minimum)
    if (result.artifact_payload_bytes + result.training_master_bytes > MAX_SAFE_INTEGER
            or not transformer and minimum <= reference < result.artifact_payload_bytes):
        raise ValueError("Mini decoder growth exceeded its exact selected cohort byte budget")
    return result


def mini_expert_cohorts_from_names(born_plan: BasicBrainPlan, runtime_profile: str, owner_names) -> tuple[MiniExpertCohort, ...]:
    """Resolve the exact consecutive expert namespace from a bounded saved index."""
    names = frozenset(name for name in owner_names if name.startswith(("decoder.experts.", "decoder.expert_prototypes.")))
    if len(names) % 4:
        raise ValueError("Mini checkpoint omitted part of its exact expert owner cohort")
    cohorts = tuple(declare_mini_expert_cohort(born_plan, runtime_profile=runtime_profile, index=index)
                    for index in range(len(names) // 4))
    expected = {owner.recipe.declaration.qualified_name for cohort in cohorts for owner in cohort.owners}
    if names != expected:
        raise ValueError("Mini checkpoint expert cohorts have a gap or foreign owner")
    return cohorts
