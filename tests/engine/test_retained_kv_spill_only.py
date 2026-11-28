import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.offload import GIB, MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager, exact_causal_attention


CPU = torch.device("cpu")


def _pager(tmp_path, *, resident=24, isolate=True):
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
                            shared_storage_pool_bytes=MIB, execution_device="cpu",
                            shared_ledger=SharedResourceLedger(tmp_path / "ledger.sqlite3"))
    pager = WorkingAttentionPager(tmp_path / "context", resource_policy=policy,
        resident_budget_bytes=resident, scratch_budget_bytes=256 * 1024,
        device_tile_budget_bytes=MIB, page_tokens=2, retained_kv_spill_only=isolate)
    return pager, policy


def test_ordinary_owned_spill_and_autograd_never_use_retained_kv_scratch(tmp_path, monkeypatch):
    pager, policy = _pager(tmp_path, resident=16)
    reserve = policy.reserve_spill
    grants = []

    def observe(amount, operation):
        grants.append((amount, operation))
        return reserve(amount, operation)

    monkeypatch.setattr(policy, "reserve_spill", observe)
    try:
        with pytest.raises(NeuralStateResourcePause, match="retained KV"):
            pager.reserve_owned_spill(8).release()
        with pytest.raises(NeuralStateResourcePause, match="resident"):
            pager.save_activation(torch.ones(5)).close()
        tensors = [torch.ones((1, 1, 3, 2), requires_grad=True) for _ in range(3)]
        with pager.activate(), pytest.raises(NeuralStateResourcePause, match="resident"):
            exact_causal_attention(*tensors, query_chunk_tokens=2, key_chunk_tokens=2)
        assert not grants and not pager.directory.exists()
        assert not (pager.status()["spillBytes"] or pager.status()["livePages"])
    finally:
        pager.close()


def test_preserved_kv_lineage_spills_exact_cpu_pages_while_saved_activity_stays_in_ram(tmp_path, monkeypatch):
    pager, policy = _pager(tmp_path)
    placed = []
    allocate = policy.allocate_spill_file

    def observe(*args, **kwargs):
        placed.append(args)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(policy, "allocate_spill_file", observe)
    retained = torch.tensor([[[[1.25, -2.0], [3.0, -0.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]]])
    ordinary = torch.tensor([11., 13.])
    resident = sequence = inherited = None
    try:
        with acceleration_scope(True):
            resident = pager.save_activation(ordinary)
            sequence = pager.sequence(retained[:, :, :3, :], _fixed_tail=True)
            assert sequence.ends == [2, 3]
            original_page = pager._pages[sequence.pages[0]]
            assert original_page.path.parent == pager.directory and original_page.retained_context is True
            assert original_page.tensor is None and original_page.capacity is None
            assert original_page.path.read_bytes() == retained[:, :, :2, :].contiguous().numpy().tobytes()
            assert pager._pages[resident.pages[0]].path is None  # Oldest page was ineligible for spilling.
            restored = resident.restore()
            assert torch.equal(restored, ordinary)
            assert not pager.status().get("cpuSavedActivationMappingCount")
            inherited = sequence.fork()
            inherited.append(retained[:, :, 3:, :])
        assert inherited.ends == [2, 4, 5] and sequence.ends == [2, 3]
        assert all(pager._pages[identifier].retained_context is True for identifier in inherited.pages)
        assert inherited.read(1, 5, CPU).contiguous().numpy().tobytes() == retained[:, :, 1:, :].contiguous().numpy().tobytes()
        assert torch.equal(sequence.read(0, 3, CPU), retained[:, :, :3, :])
        assert not placed and pager.status()["retainedKvSpillOnly"] is True
        allocated = [page.path for page in pager._pages.values() if page.path is not None]
        assert pager.status()["spillBytes"] == sum(path.stat().st_blocks * 512 for path in allocated) > 0
    finally:
        for owner in (inherited, sequence, resident):
            if owner is not None:
                owner.close()
        pager.close()
    assert not list(pager.directory.iterdir()) and pager.status()["spillBytes"] == 0
    quota = policy.shared_ledger.status()
    assert quota["physicalSpillUsageBytes"] == quota["pendingSpillBytes"] == 0


def test_policy_switch_cannot_reclassify_an_existing_spilled_activity_owner(tmp_path):
    pager, _ = _pager(tmp_path, resident=0, isolate=False)
    owner = pager.save_activation(torch.tensor([1., 2.]))
    try:
        old_path = pager._pages[owner.pages[0]].path
        before = old_path.read_bytes()
        with pytest.raises(NeuralStateResourcePause, match="empty"):
            pager.configure_retained_kv_spill_only(True)
        assert old_path.read_bytes() == before
    finally:
        owner.close()
    pager.configure_retained_kv_spill_only(True)
    assert pager.retained_kv_spill_only is True
    pager.configure_retained_kv_spill_only(False)
    assert pager.retained_kv_spill_only is False
    pager.close()


def test_stock_execution_codec_restores_kv_and_saved_activity_with_separate_lineage(tmp_path):
    from omni_core.execution_state_codec import ExecutionStateReader, ExecutionStateWriter

    source, _ = _pager(tmp_path, resident=256)
    target, _ = _pager(tmp_path, resident=24)
    directory = tmp_path / "selected-execution"
    directory.mkdir()
    expected_kv = torch.arange(10, dtype=torch.float32).reshape(1, 1, 5, 2)
    expected_saved = torch.tensor([2., -3.])
    keys = source.sequence(expected_kv)
    saved = source.save_activation(expected_saved)
    reader = None
    try:
        writer = ExecutionStateWriter(directory)
        state = writer.encode({"saved": saved, "keys": keys})
        reader = ExecutionStateReader(directory, writer.files, pager=target, device=CPU)
        restored = reader.decode(state)
        activity, retained = restored["saved"], restored["keys"]
        assert all(target._pages[page].retained_context is False for page in activity.pages)
        assert all(target._pages[page].retained_context is True for page in retained.pages)
        assert torch.equal(activity.restore(), expected_saved)
        assert torch.equal(retained.read(0, 5, CPU), expected_kv) and retained.ends == [2, 4, 5]
        assert all(target._pages[page].path is None for page in activity.pages)
        assert target.status()["spillBytes"] > 0
    finally:
        if reader is not None:
            reader.close()
        saved.close()
        keys.close()
        source.close()
        target.close()
    assert not target.status()["spillBytes"]
