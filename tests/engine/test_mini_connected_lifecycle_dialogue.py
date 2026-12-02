import pytest

from omni_core.recent_token_activity import RecentTokenActivity


_FIRST, _SECOND = "a" * 64, "b" * 64


def _span(identifier, scope):
    return {"tokenCount": 1, "afterimageId": identifier, "lifecycleScope": scope}


def test_inherited_dialogue_resolves_colliding_ids_on_original_clocks_after_serialization():
    tokens = [17, 19, 23, 29]
    source = RecentTokenActivity([_span("same-id", _FIRST), _span("", _FIRST),
        _span("same-id", _SECOND), _span("second-latest", _SECOND)])
    restored = RecentTokenActivity.from_state(source.metadata(tokens), tokens)
    assert restored.metadata(tokens) == source.metadata(tokens)

    old = {"id": "same-id", "lastActiveCycle": 2, "strength": 1., "activityScore": 1.}
    current = {"id": "same-id", "lastActiveCycle": 7, "strength": 1., "activityScore": 1.}
    assert restored.cool(tokens, (), 1000, scoped_lifecycles={_FIRST: ([old], 100), _SECOND: ([current], 7)},
        protected_episode_ids={"same-id"}) == [19, 23, 29]


def test_each_source_keeps_its_latest_span_without_pinning_older_links_forever():
    tokens = [17, 19, 23, 29]
    activity = RecentTokenActivity([_span("expired-first", _FIRST), _span("latest-first", _FIRST),
        _span("expired-second", _SECOND), _span("latest-second", _SECOND)])
    assert activity.cool(tokens, (), 1000, scoped_lifecycles={_FIRST: ([], 100), _SECOND: ([], 40)}) == [19, 29]


def test_new_observed_effect_releases_the_expired_inherited_latest_span():
    tokens = [19, 29]
    activity = RecentTokenActivity([_span("latest-first", _FIRST), _span("latest-second", _SECOND)])
    activity.supersede_lifecycle_scopes({_FIRST})
    restored = RecentTokenActivity.from_state(activity.metadata(tokens), tokens)
    assert restored.cool(tokens, (), 1000, scoped_lifecycles={_FIRST: ([], 100), _SECOND: ([], 40)}) == [29]


def test_scoped_dialogue_refuses_missing_owner_without_mutating_tokens_or_spans():
    tokens = [17, 19]
    activity = RecentTokenActivity([_span("item", _FIRST), _span("another", _SECOND)])
    before = activity.metadata(tokens)
    with pytest.raises(ValueError, match="lifecycle"):
        activity.cool(tokens, (), 0, scoped_lifecycles={_FIRST: ([], 1)})
    assert activity.metadata(tokens) == before


@pytest.mark.parametrize("source,importance,resting,sensory,prediction", [
    ("conversation", .7, False, False, 0.),
    ("mcp-app", .7, False, False, 0.),
    ("conversation-audio", .7, False, True, .6),
    ("rest", .5, True, False, 0.),
])
def test_only_the_owner_that_admitted_a_real_event_advances_its_lifecycle(monkeypatch, source, importance, resting, sensory, prediction):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch

    from omni_core.mini_connected_lifecycle_runtime import lifecycle_scope_id, settle_regional_admissions
    from omni_core.mini_connected_lifecycle_store import LifecycleScope
    from omni_core.memory_lifecycle import OrganicMemoryLifecycle

    regions = [{"sourceId": "first-mini", "rootSha256": _FIRST, "dModel": 2},
        {"sourceId": "second-mini", "rootSha256": _SECOND, "dModel": 1}]
    first, second = OrganicMemoryLifecycle(cycle=23), OrganicMemoryLifecycle(cycle=9)
    descriptor = {"graphId": "merged-mini", "sha256": "c" * 64, "regions": regions}
    selected = [("mini-region-0", SimpleNamespace(assembly_by_id={"local": {}}, learning=nullcontext)),
                ("mini-region-1", SimpleNamespace(assembly_by_id={"local": {}}, learning=nullcontext))]
    leaves = [SimpleNamespace(identity=SimpleNamespace(region_id=region), router=object(),
        config=SimpleNamespace(forgetting_rate=.05, long_term_threshold=.5)) for region, _ in selected]
    seen = []

    def settle(self, *, memory, router, **kwargs):
        seen.append((memory, router, kwargs["assembly_id"], kwargs["vector"].tolist(), kwargs["spike_rate"],
            kwargs["source"], kwargs["importance"], kwargs["resting"], kwargs["prediction_error"]))
        self.cycle += 1
        return {"recurringAssemblyId": "", "afterimageId": "settled"}

    monkeypatch.setattr(OrganicMemoryLifecycle, "settle", settle)
    from omni_core import mini_connected_lifecycle_runtime as runtime
    monkeypatch.setattr(runtime, "require_regional_lifecycle_sources", lambda *_: None)
    original_activity = RecentTokenActivity([_span("held", lifecycle_scope_id("second-mini", _SECOND))])
    brain = SimpleNamespace(_mini_connected_regional_lifecycles={LifecycleScope("first-mini", _FIRST, 2): first,
        LifecycleScope("second-mini", _SECOND, 1): second}, _mini_connected_mount=SimpleNamespace(require_owner=lambda: None, retiring=False),
        _mini_connected_cortex=SimpleNamespace(_descriptor=descriptor, _require=lambda: leaves, widths=(2, 1)),
        config=SimpleNamespace(spiking_dynamics=True),
        memory=SimpleNamespace(iter_memories=lambda: iter(selected)),
        resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()), _cool_recent_dialogue=lambda: None,
        _recent_token_activity=lambda: original_activity)
    experience = {"idea": torch.tensor([[9., 7., 5.]]), "spiking": {"spike_rate": .25,
        "regions": ({"regionId": "mini-region-0", "spike_rate": .38}, {"regionId": "mini-region-1", "spike_rate": .12})},
        "training": {"loss": 0.}}
    effect = {"regionId": "mini-region-1", "sourceParentId": "second-mini", "assembly_id": "mini-region-1/local", "novelty": .6}
    if sensory:
        experience.pop("training")  # The native learned novelty is the measured sensory prediction error.
    assert settle_regional_admissions(brain, (effect,), experience, source=source, importance=importance,
        resting=resting, sensory=sensory)
    assert (first.cycle, second.cycle) == (23, 10)
    assert seen == [(selected[1][1], leaves[1].router, "local", [[5.]], .12, source, importance, resting, prediction)]
    assert bool(original_activity.spans[0].get("lifecycleSuperseded")) is (source in ("conversation", "conversation-audio"))


def test_selected_working_cohort_remounts_dialogue_owner_and_can_retire_it(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import struct

    from omni_core import mini_connected_controller_state as controller
    from omni_core import mini_connected_lifecycle_runtime as runtime
    from omni_core.brain import AdaptiveBrain
    from omni_core.tokenizer import ByteTokenizer
    from omni_core.mini_connected_application_state import (
        _open_application_stores, _open_mini_connected_genesis_stores, save_application_state,
    )
    from omni_core.mini_connected_lifecycle_store import LifecycleScope
    from omni_core.offload import MIB, ResourcePolicy
    from tests.engine.test_mini_connected_lifecycle_store import _life

    engine = tmp_path / "merged-mini" / "engine"
    scratch = engine / ".mini-assembly-lifecycle"
    scratch.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="merged-mini", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    leaves = [{"sourceId": "first-mini", "rootSha256": _FIRST, "dModel": 2},
        {"sourceId": "second-mini", "rootSha256": _SECOND, "dModel": 1}]
    descriptor = {"graphId": "merged-mini", "sha256": "c" * 64, "regions": leaves}
    lifecycle = _life(13, (-0., .75))
    scope = LifecycleScope("first-mini", _FIRST, 2)
    span = _span(lifecycle.afterimage_items[0]["id"], runtime.lifecycle_scope_id("first-mini", _FIRST))
    selected_root = {"architectureSha256": descriptor["sha256"]}
    mount = SimpleNamespace(checkpoint=SimpleNamespace(selected_root=selected_root))
    monkeypatch.setattr(controller, "_require_controller", lambda *_: mount)
    fences = set()
    monkeypatch.setattr(runtime, "read_source_fence", lambda owner, **_: {} if owner in fences else None)

    def brain():
        return SimpleNamespace(brain_id="merged-mini", _mini_connected_mount=mount,
            _mini_connected_cortex=SimpleNamespace(_descriptor=descriptor), resource_policy=policy,
            recent_token_activity=RecentTokenActivity([dict(span)]), recent_token_context=[ByteTokenizer.human_id],
            config=SimpleNamespace(max_seq_len=64), tokenizer=ByteTokenizer(),
            _recent_token_activity=lambda: RecentTokenActivity([dict(span)]))

    original = brain()
    original._mini_connected_regional_lifecycles = {scope: lifecycle}
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "first", policy, cancelled=None) as stores:
        runtime.stage_regional_lifecycles(original, stores)
        first = save_application_state(engine, stores, policy, None)
    selected_root["applicationState"] = first
    reopened = brain()
    with _open_application_stores(engine, scratch / "next", policy, first) as stores:
        runtime.restore_regional_lifecycles(reopened, stores, descriptor)
        observed = reopened._mini_connected_regional_lifecycles[scope]
        assert observed.metadata() == lifecycle.metadata()
        assert observed.afterimage_vectors[0].numpy().tobytes() == struct.pack("<2f", -0., .75)
        fences.add("first-mini")
        with pytest.raises(ValueError, match="source exclusions"):
            runtime.regional_lifecycles_for_dialogue(reopened, reopened.recent_token_activity)
        with pytest.raises(ValueError, match="source exclusions"):
            AdaptiveBrain._prompt_with_recent_context(reopened, "continue")
        assert runtime.retire_regional_lifecycles(reopened, stores) == (1, 2)
        retired = save_application_state(engine, stores, policy, None)
    selected_root["applicationState"] = retired
    cleared = brain()
    cleared.recent_token_activity = RecentTokenActivity()
    with _open_application_stores(engine, scratch / "cleared", policy, retired) as stores:
        runtime.restore_regional_lifecycles(cleared, stores, descriptor)
        assert runtime.regional_lifecycles_for_dialogue(cleared, cleared.recent_token_activity) is None
