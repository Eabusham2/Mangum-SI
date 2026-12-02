import json

import pytest

from omni_core.mini_connected_adoption import MiniConnectedLoadPlan
from omni_core.mini_connected_load_authority import _descriptor
from omni_core.mini_connected_merge import MiniConnectedAssemblyPlan, MiniConnectedParentSource
from omni_core.offload import ResourcePolicy


def _wire(storage):
    engine = storage / "engine"
    engine.mkdir(parents=True)
    launch = (storage.name, 100, "11111111-2222-3333-4444-555555555555", "fixture-request", 101)
    return engine, launch, {
        "format": "omni-main-mini-connected-load-handoff", "version": 1, "operation": "load", "executionDevice": "cpu",
        "hardwareTier": "micro", "requestId": launch[3], "brainId": storage.name, "storageDirectory": str(storage),
        "filesystemDeviceId": str(engine.stat().st_dev), "architectureSha256": "a" * 64, "selectedRootSha256": "b" * 64,
        "mainPid": launch[1], "mainSession": launch[2], "ramEpoch": 7, "ramBudgetBytes": 5000, "requiredRamBytes": 4000,
        "storagePoolBytes": 65536, "requiredStorageBytes": 4096,
        "pager": {"cpuHotBytes": 320, "residentBytes": 512, "tileBytes": 128, "pageTokens": 8, "scratchBytes": 0}
    }


def test_connected_merge_validates_the_primary_cpu_plan_without_load_only_region_scratch(tmp_path):
    storage = tmp_path.resolve() / "merged-mini"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    payer = ResourcePolicy(engine, shared_resource_owner_id=storage.name, shared_storage_pool_bytes=65536,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    parents = tuple(MiniConnectedParentSource(name, f"merge/parents/{name}/engine", "a" * 64, "b" * 64)
        for name in ("first-mini", "second-mini"))
    MiniConnectedAssemblyPlan(payer, parents, 320, 512, 0, 128, 8).require(storage)


def test_connected_load_constructs_an_owned_cpu_payer_with_reviewed_ram_preference(tmp_path):
    storage = tmp_path.resolve() / "format9-test"
    engine, launch, wire = _wire(storage)
    wire["ramPreference"] = {"mode": "manual", "startPercent": 37.5, "automaticIncrease": True}
    value = _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)
    from omni_core.mini_connected_load_authority import _load_resource_policy

    payer = _load_resource_policy(engine, storage.name, value)
    assert payer.shared_resource_owner_id == storage.name
    assert payer.configured_system_ram_share_percent == 37.5
    assert payer.device_resources.settings["allocations"] == [
        {"deviceId": "ram:system", "enabled": True, "mode": "manual", "percent": 37.5, "autoIncrease": True}]
    MiniConnectedLoadPlan(payer, "b" * 64, 320, 512, 0, 128, 8).require(storage)
    wire["ramPreference"]["automaticIncrease"] = False
    with pytest.raises(ValueError, match="RAM"):
        _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)


def test_connected_load_keeps_a_regional_projection_as_intent_without_activating_a_device(tmp_path):
    from omni_core.mini_connected_load_authority import _load_resource_policy

    storage = tmp_path.resolve() / "format9-test"
    engine, launch, wire = _wire(storage)
    wire["regionalProjection"] = {"deviceId": "mps:0", "regionIds": ["mini-region-1"]}
    value = _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)
    payer = _load_resource_policy(engine, storage.name, value)
    assert payer.execution_device == "cpu" and payer.device_resources is None
    assert payer._mini_regional_projection == ("mps:0", ("mini-region-1",))
    wire["regionalProjection"]["regionIds"].append("mini-region-1")
    with pytest.raises(ValueError, match="regional projection"):
        _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)


def test_connected_load_gives_the_cohort_a_distinct_cpu_payer_intent(tmp_path):
    from omni_core.mini_connected_load_authority import _load_resource_policy

    storage = tmp_path.resolve() / "format9-test"
    engine, launch, wire = _wire(storage)
    first = "cuda:GPU-00112233-0123-4567-89ab-fedcba098765"
    second = "cuda:GPU-01234567-0123-4567-89ab-fedcba098765"
    wire["cudaProjectionCohort"] = [{"deviceId": second, "regionIds": ["mini-region-1"]},
                                    {"deviceId": first, "regionIds": ["mini-region-0"]}]
    value = _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)
    payer = _load_resource_policy(engine, storage.name, value)
    assert payer.execution_device == "cpu" and payer.device_resources is None
    assert payer._mini_regional_cuda_projection_cohort == ((first, ("mini-region-0",)), (second, ("mini-region-1",)))
    wire["regionalProjection"] = wire["cudaProjectionCohort"][0]
    with pytest.raises(ValueError, match="cohort.*single|single.*cohort"):
        _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)


def test_connected_load_maps_cold_kv_to_only_its_original_region_and_checked_drive(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    import torch
    from omni_core.model import CausalSelfAttention
    from omni_core.offload import NeuralStateResourcePause
    from omni_core.working_attention_paging import WorkingAttentionCancelled, WorkingAttentionPager, current_working_attention_pager

    storage = tmp_path.resolve() / "format9-test"
    engine, launch, wire = _wire(storage)
    selected = tmp_path.resolve() / "external"
    selected.mkdir()
    backing = selected / ".omni-spill-test"
    backing.mkdir()
    path_id = "storage:" + hashlib.sha256(str(selected).encode()).hexdigest()[:24]
    wire["requiredStorageBytes"] = 49152
    wire["kvPlacement"] = {"storageSettings": {"version": 1, "allowStorageSpill": True, "autoIncreaseStorage": False,
        "storageDirectories": [str(selected)], "allocations": [{"deviceId": path_id, "enabled": True, "mode": "manual",
            "percent": 100, "autoIncrease": False}]},
        "regions": [{"regionId": "mini-region-0", "scratchBytes": 0}, {"regionId": "mini-region-1", "scratchBytes": 32768}]}
    wire["regionalProjection"] = {"deviceId": "mps:0", "regionIds": ["mini-region-1"]}
    value = _descriptor(json.dumps(wire), 7, launch, storage, engine.stat().st_dev)
    from omni_core.mini_connected_load_authority import _load_resource_policy
    from omni_core import mini_connected_cache_proof as proof
    from omni_core.connected_regions import _ConnectedInferenceCache
    from omni_core.mini_connected_decoder import MiniConnectedDecoder, _make_regional_working_pager
    from omni_core.mini_projection_preferences import mini_cpu_policy_can_borrow_projection
    from omni_core.model import _AttentionInferenceCache, _WorkspaceInferenceChunk
    from omni_core.shared_resource_ledger import SharedResourceLedger

    payer = _load_resource_policy(engine, storage.name, value)
    payer._shared_ledger_instance = SharedResourceLedger(tmp_path / "quota.sqlite3")
    ledger = payer.shared_ledger
    with ledger._transaction() as db:
        root_stat, backing_stat = selected.stat(), backing.stat()
        db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)", ("picked", str(selected), str(backing),
            str(root_stat.st_dev), str(root_stat.st_ino), str(backing_stat.st_dev), str(backing_stat.st_ino), "selected-volume", 0))
        db.execute("INSERT INTO drive_access VALUES (?,?)", (storage.name, "picked"))
    payer.require_retained_kv_drive_placement()
    plan = MiniConnectedLoadPlan(payer, "b" * 64, 320, 128, 0, 128 * 1024, 2, None, (0, 32768))
    plan.require(storage)
    assert payer.allocate_spill_file(4096, "no selected weight spill", ".packed-page") is None
    assert payer.allocate_spill_file(4096, "no selected ordinary activity spill", ".activity") is None
    working = WorkingAttentionPager(engine / "root", resident_budget_bytes=128, scratch_budget_bytes=0,
        device_tile_budget_bytes=128 * 1024, page_tokens=2, resource_policy=payer)
    first, second = [_make_regional_working_pager(engine / str(index), working, 2, index, plan.region_scratch_bytes) for index in range(2)]
    expected = torch.arange(10, dtype=torch.float32).reshape(1, 1, 5, 2)
    try:
        assert first.scratch_budget_bytes == working.scratch_budget_bytes == 0
        assert second.scratch_budget_bytes == 32768
        with pytest.raises(NeuralStateResourcePause):
            first.sequence(torch.cat((expected, expected), dim=2))
        with pytest.raises(NeuralStateResourcePause, match="retained KV"):
            second.reserve_owned_spill(4)
        # Original attention cache/pager code, without constructing any weights
        # or model. Fixed rows substitute only the projections and readout.
        attention = object.__new__(CausalSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.eval()
        attention._project = lambda hidden, offset: (hidden, hidden, hidden)
        attention._attend = lambda query, *_: query
        decoder = object.__new__(MiniConnectedDecoder)
        torch.nn.Module.__init__(decoder)
        decoder.working_attention_pager = working
        decoder.regions = [SimpleNamespace(decoder=SimpleNamespace(working_attention_pager=pager, blocks=[attention]))
            for pager in (first, second)]
        cancelled = [False]
        with working.activate(cancelled=lambda: cancelled[0]), torch.no_grad():
            _, legacy = attention.forward_cached(expected[:, :, :1])
            try:
                _, original = decoder._forward_cached_region(1, 0, expected[:, :, 1:2], legacy)
                assert original is legacy and legacy.key.pager is working
            finally:
                legacy.close()
            _, pair = decoder._forward_cached_region(1, 0, expected[:, :, :2], None)
            try:
                _, appended = decoder._forward_cached_region(1, 0, expected[:, :, 2:], pair)
                assert appended is pair and pair.key.pager is pair.value.pager is second
                assert torch.equal(pair.key.read(0, 5, torch.device("cpu")), expected)
                assert torch.equal(pair.value.read(0, 5, torch.device("cpu")), expected)
                paths = [page.path for page in second._pages.values() if page.path is not None]
                assert paths and all(path.parent.parent == backing for path in paths)
                assert working.status()["livePages"] == first.status()["livePages"] == 0
                assert current_working_attention_pager() is working
                assert mini_cpu_policy_can_borrow_projection(payer)
                settings = payer.device_resources.settings
                settings["autoIncreaseStorage"] = True
                try:
                    assert not mini_cpu_policy_can_borrow_projection(payer)
                finally:
                    settings["autoIncreaseStorage"] = False
                monkeypatch.setattr(proof, "_cache_pagers", lambda _: ((working, first, second), payer))
                one = expected[..., :1].contiguous()
                warm = _AttentionInferenceCache(first.sequence(one), first.sequence(one))
                widths = (1, 2)
                workspace = [[_WorkspaceInferenceChunk(*(working.save_activation(torch.zeros(shape))
                    for shape in ((1, width), (1, 1), (1, 1, width))))] for width in widths]
                model = SimpleNamespace(config=SimpleNamespace(max_seq_len=16), widths=widths, regions=tuple(
                    SimpleNamespace(config=SimpleNamespace(idea_dim=width), router=SimpleNamespace(neurons=1),
                        decoder=SimpleNamespace(global_workspace=SimpleNamespace(slots=1, query_chunk_slots=1),
                            blocks=[SimpleNamespace(attention=SimpleNamespace(n_heads=1, head_dim=width,
                                query_chunk_tokens=1, key_chunk_tokens=2))])) for width in widths))
                rec = [(torch.zeros(1, width), torch.zeros(1, 1), torch.zeros(1, 1)) for width in widths]
                cache = _ConnectedInferenceCache(5, "fixture", workspace, [[warm], [pair]], rec,
                    [torch.zeros(1, width) for width in widths], [None, None])
                try:
                    demand, receipt = proof.connected_cached_receipt(model, cache, contents=True)
                    assert demand is not None and receipt[0] == 5
                    assert proof.connected_cached_receipt(model, cache) == (demand, None)
                    page = next(page for page in second._pages.values() if page.path is not None)
                    digest = page.digest
                    try:
                        page.digest = "0" * 64
                        with pytest.raises(ValueError, match="source bytes"):
                            proof.connected_cached_receipt(model, cache, contents=True)
                    finally:
                        page.digest = digest
                finally:
                    warm.close()
                    for chunks in workspace:
                        for chunk in chunks:
                            chunk.close()
                cancelled[0] = True
                with pytest.raises(WorkingAttentionCancelled):
                    decoder._forward_cached_region(1, 0, expected[:, :, :1], pair)
                cancelled[0] = False
            finally:
                pair.close()
    finally:
        first.close()
        second.close()
        working.close()
    assert not any(path.exists() for path in paths)
    assert ledger.status()["physicalSpillUsageBytes"] == 0
