import math

import pytest
import torch
from torch.nn import functional as F

from omni_core.acceleration import acceleration_scope
from omni_core.connected_regions import ConnectedModalityHub
from omni_core.mini_connected_decoder import load_mini_connected_decoder
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources, verify_mini_connected_sources
from omni_core.mini_native_linear import MiniNativeLinear, mini_linear_learning
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import _raw_sha, parents, policy


@pytest.fixture
def connected(tmp_path, parents, policy):
    stage = tmp_path / "sensory-stage"
    descriptor = stage_mini_connected_sources(stage, "mini-connected-senses", tuple(row[0] for row in parents), policy=policy)
    pager = NativeCorePager(tmp_path / "links", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
                            resource_policy=policy, reserve_disk=policy.require_disk)
    working = WorkingAttentionPager(tmp_path / "activity", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
                                    device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    decoder = None
    try:
        bank = construct_mini_connected_links(stage, descriptor, pager)
        decoder = load_mini_connected_decoder(stage, descriptor, bank, working, tmp_path / "regions")
        yield decoder, bank, stage, descriptor, pager
    finally:
        if decoder is not None:
            decoder.close()
        working.close()
        pager.close()


def _frame():
    return torch.linspace(0, 1, 3 * 8 * 8).reshape(1, 3, 8, 8)


def test_joined_mini_perception_and_imagination_choice_reuse_both_actual_region_owners(connected):
    decoder, bank, _stage, descriptor, pager = connected
    hub = getattr(decoder, "modalities", None)
    assert type(hub) is ConnectedModalityHub and hub.connected_decoder is decoder
    with pytest.raises(ValueError, match="issued LittleBit link bank"):
        ConnectedModalityHub(decoder)
    assert hub.selector is bank.modality_selector and type(hub.selector) is MiniNativeLinear
    role = descriptor["modalitySelector"]
    assert (role["name"], role["rows"], role["columns"], role["bias"], role["ranks"], role["payloadBytes"]) == (
        "modalities.selector", 2, 80, True, [2], 193)
    assert pager._owners[hub.selector.owner].name == "modalities.selector"
    assert len(bank.link_views()) == 8 and "modalities" not in decoder._modules
    assert hub.selector.owner not in set(decoder.modules())  # No secondary registered owner path.
    left, right = decoder.regions
    assert (left.config.image_size, right.config.image_size) == (8, 12)
    frame = _frame()
    with torch.no_grad(), acceleration_scope(False):
        percept = hub.perception_embedding("image", frame)
        left_cue = left.modalities.perception_embedding("image", frame)
        right_cue = right.modalities.perception_embedding("image", F.interpolate(frame, size=(12, 12), mode="nearest"))
        assert torch.equal(percept, torch.cat((left_cue, right_cue), dim=-1))
        assert percept.shape == (1, 80) and bool(torch.isfinite(percept).all())
        original_logits = (left.modalities.imagination_logits(left_cue) +
                           right.modalities.imagination_logits(right_cue)) / math.sqrt(2)
        assert torch.equal(hub.imagination_logits(percept), original_logits)
        selected, probabilities = hub.select_imagination(percept, enabled=("image",))
        assert selected == "image" and probabilities == {"image": 1.0, "audio": 0.0, "video": 0.0}


def test_joined_image_uses_the_learned_selector_without_advancing_decoder_actions_or_global_rng(connected, parents, policy):
    decoder, bank, stage, descriptor, _pager = connected
    hub = getattr(decoder, "modalities", None)
    assert type(hub) is ConnectedModalityHub
    selector = hub.selector
    ids = torch.tensor([[3, 7, 19]])
    with torch.no_grad(), acceleration_scope(False):
        idea = hub.perception_embedding("image", _frame())
        actions = decoder(ids, memory_bias=idea)["action_logits"].clone()
        rng = torch.random.get_rng_state()
        image = hub.generate("image", idea, seed=61)
        assert torch.equal(torch.random.get_rng_state(), rng)

    with mini_linear_learning(((selector, 0),)) as (update,):
        preferences = selector(idea)
        (preferences[0, 0] - preferences[0, 1]).backward()
        with torch.no_grad():
            bias = update.training_state.bias
            assert bool(bias.grad.ne(0).all())
            bias.sub_(0.25 * bias.grad)
        update.publish()

    previews = []
    with torch.no_grad(), acceleration_scope(False):
        changed = hub.generate("image", idea, seed=61, maximum_previews=2,
                               preview_callback=lambda progress, value: previews.append((progress, value.clone())))
        assert changed.shape == (1, 3, 8, 8) and bool(torch.isfinite(changed).all())
        assert selector is bank.modality_selector and selector.owner.revision == 1
        assert not torch.equal(image, changed)
        assert torch.equal(hub.generate("image", idea, seed=61), changed)
        assert 1 <= len(previews) <= 2 and previews[-1][0] == 1.0 and torch.equal(previews[-1][1], changed)
        assert torch.equal(decoder(ids, memory_bias=idea)["action_logits"], actions)
        assert torch.equal(torch.random.get_rng_state(), rng)
    for path, (source, *_) in zip(verify_mini_connected_sources(stage, descriptor["sha256"], policy=policy), parents, strict=True):
        assert _raw_sha(path / "brain.json") == _raw_sha(source["enginePath"] / "brain.json") == source["rootSha256"]
