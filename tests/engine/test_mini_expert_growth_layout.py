"""Constructor-free fixtures for a single native Mini expert cohort."""
import pytest

from omni_core.basic_brain_factory import basic_brain_plan_record, build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.mini_expert_growth_layout import declare_mini_depth_cohort, declare_mini_expert_cohort
from omni_core.mini_native_architecture import POOLED_RUNTIME_PROFILE, RUNTIME_PROFILE, mini_factor_layouts


def _plan(width):
    # Same decoder/expert geometry as the original personal and Workstation
    # Mini births. This creates a recipe, not modules or learned weights.
    return build_basic_brain_plan(OmniConfig(
        d_model=width, idea_dim=width, n_heads=4 if width < 128 else 8, n_layers=6 if width == 192 else 3,
        d_ff=3 * width, vsa_dim=4 * width, router_neurons=width, working_memory_slots=32,
        modality_channels=24 if width == 192 else 16, image_size=16, audio_samples=1024 if width == 192 else 256,
        video_frames=4, max_seq_len=2048,
    ))


LOW = "native-mini-littlebit-f16-transformer-010-v1"
HIGH = "native-mini-littlebit-f16-transformer-055-v1"


@pytest.mark.parametrize("born_profile", [POOLED_RUNTIME_PROFILE, RUNTIME_PROFILE, LOW, HIGH])
def test_append_uses_original_expert_geometry_and_spends_only_the_new_cohort_budget(born_profile):
    plan = _plan(192)
    basis = basic_brain_plan_record(plan)
    original_layouts = mini_factor_layouts(basis, born_profile)
    cohort = declare_mini_expert_cohort(plan, runtime_profile=born_profile, index=2)
    assert cohort.birth_plan_sha256 == plan.record_sha256
    assert (cohort.logical_weights, cohort.reference_budget_bytes, cohort.minimum_payload_bytes,
            cohort.artifact_payload_bytes, cohort.training_master_bytes, cohort.overhead_bytes) == (
                166272, 6235, 4573, 6209, 98460, 0)
    assert [(owner.recipe.declaration.qualified_name, owner.request.kind,
             None if owner.layout is None else (owner.layout.rows, owner.layout.cols, owner.layout.ranks),
             owner.recipe.weight_initial_level) for owner in cohort.owners] == [
        ("decoder.experts.2.norm.scale_delta.owner", "rms", None, 0),
        ("decoder.experts.2.network.up", "linear", (576, 192, (19,)), None),
        ("decoder.experts.2.network.down", "linear", (192, 288, (17,)), 0),
        ("decoder.expert_prototypes.2", "linear", (1, 192, (1,)), None),
    ]
    assert set(original_layouts).isdisjoint(owner.recipe.declaration.qualified_name for owner in cohort.owners)
    assert basic_brain_plan_record(plan) == basis and mini_factor_layouts(basis, born_profile) == original_layouts


def test_existing_legacy_small_cohort_discloses_minimum_overhead_without_relaxing_pooled_birth():
    plan = _plan(96)
    cohort = declare_mini_expert_cohort(plan, runtime_profile=RUNTIME_PROFILE, index=0)
    assert (cohort.logical_weights, cohort.reference_budget_bytes, cohort.minimum_payload_bytes,
            cohort.artifact_payload_bytes, cohort.overhead_bytes) == (41664, 1562, 2305, 2305, 743)
    assert [owner.layout.ranks for owner in cohort.owners if owner.layout is not None] == [(8,), (8,), (1,)]
    with pytest.raises(ValueError, match="minimum.*0.30"):
        declare_mini_expert_cohort(plan, runtime_profile=POOLED_RUNTIME_PROFILE, index=0)


@pytest.mark.parametrize("index", [True, -1, 1 << 53])
def test_expert_cohort_refuses_invalid_append_frontiers(index):
    with pytest.raises(ValueError, match="frontier"):
        declare_mini_expert_cohort(_plan(96), runtime_profile=RUNTIME_PROFILE, index=index)


@pytest.mark.parametrize(("profile", "ranks", "group", "reference"), [
    (LOW, [(11,), (12,), (10,), (10,)], 4, 5990),
    (HIGH, [(23, 23), (10, 10), (29, 29), (23, 23)], 1, 32947),
])
def test_each_appended_decoder_block_preserves_its_transformer_profile(profile, ranks, group, reference):
    plan = _plan(192)
    block = declare_mini_depth_cohort(plan, runtime_profile=profile, index=6)
    assert block.reference_budget_bytes == reference
    assert [row.layout.ranks for row in block.owners if row.layout] == ranks
    assert [row.layout.scale_group for row in block.owners if row.layout] == [group] * 4
    assert [(row.packed_bytes, row.master_bytes) for row in block.owners if row.layout is None] == [(384, 768)] * 2
