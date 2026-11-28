"""Short, constructor-free checks for the retained Mini depth boundary."""
from types import SimpleNamespace

import pytest

from omni_core.mini_connected_decoder import MiniConnectedDecoder
from omni_core.mini_connected_depth_growth_state import advance_mini_connected_depth_growth, mini_connected_depth_frontier
from omni_core.mini_expert_growth_layout import RUNTIME_PROFILE
from tests.engine.test_mini_expert_growth_layout import _plan


def test_native_depth_uses_the_same_zero_residual_block_recipe_as_basic():
    from omni_core import mini_expert_growth_layout as growth

    declare = getattr(growth, "declare_mini_depth_cohort", None)
    assert callable(declare), "Mini retained depth has no native append recipe"
    cohort = declare(_plan(192), runtime_profile=RUNTIME_PROFILE, index=6)
    assert [(row.recipe.declaration.qualified_name.removeprefix("decoder.blocks.6."),
             row.recipe.weight_initial_level, row.layout is None) for row in cohort.owners] == [
        ("attention_norm.scale_delta.owner", 0, True), ("attention.qkv", None, False),
        ("attention.output", 0, False), ("feed_forward_norm.scale_delta.owner", 0, True),
        ("feed_forward.up", None, False), ("feed_forward.down", 0, False),
    ]
    assert 0 < cohort.artifact_payload_bytes <= cohort.reference_budget_bytes


def test_mini_depth_refuses_mutation_without_the_original_live_mount():
    with pytest.raises(ValueError, match="original live Worker mount"):
        MiniConnectedDecoder.grow_depth(SimpleNamespace(), 1)


def test_selected_depth_appends_to_first_deepest_parent_and_seals_its_original_count():
    parents, before = ("a" * 64, "b" * 64, "c" * 64), (2, 4, 4)
    first = advance_mini_connected_depth_growth(None, parents, before, 2)
    assert first["regionIndex"] == 1 and first["retainedLayers"] == 4
    second = advance_mini_connected_depth_growth(first, parents, before, 1)
    assert mini_connected_depth_frontier(second, parents, before) == (2, 7, 4)
    with pytest.raises(ValueError, match="deepest retained parent"):
        mini_connected_depth_frontier({**second, "regionIndex": 2, "parentRootSha256": "c" * 64}, parents, before)
    with pytest.raises(ValueError, match="append coordinates"):
        mini_connected_depth_frontier({**second, "currentLayers": 3}, parents, before)


def test_grouped_depth_keeps_both_parent_frontiers_and_extends_only_its_deepest_current_region():
    parents, retained = ("a" * 64, "b" * 64, "c" * 64, "d" * 64), (3, 5, 2, 4)
    original = {"format": "omni-mini-connected-depth-growth", "version": 2, "regions": [
        {"regionIndex": 1, "parentRootSha256": parents[1], "retainedLayers": 5, "currentLayers": 6},
        {"regionIndex": 3, "parentRootSha256": parents[3], "retainedLayers": 4, "currentLayers": 8},
    ]}
    assert mini_connected_depth_frontier(original, parents, retained, grouped=True) == (3, 6, 2, 8)
    after = advance_mini_connected_depth_growth(original, parents, retained, 2, grouped=True)
    assert after["regions"] == [original["regions"][0], {**original["regions"][1], "currentLayers": 10}]
    with pytest.raises(ValueError, match="grouped"):
        mini_connected_depth_frontier(original, parents, retained)
    forged = {**original, "regions": [original["regions"][0], {**original["regions"][1], "retainedLayers": 3}]}
    with pytest.raises(ValueError, match="retained ancestor"):
        mini_connected_depth_frontier(forged, parents, retained, grouped=True)
