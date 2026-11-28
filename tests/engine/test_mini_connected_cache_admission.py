import pytest
import torch

from omni_core.mini_connected_cache_admission import fork_mini_connected_lookahead_cache
from omni_core.connected_regions import _ConnectedInferenceCache
from omni_core.model import _AttentionInferenceCache, _WorkspaceInferenceChunk
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import SavedActivityTensor, WorkingAttentionPager


@pytest.fixture
def frontier(tmp_path):
    ledger = SharedResourceLedger(tmp_path / "owner.sqlite3")
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
                            shared_ledger=ledger, execution_device="cpu")
    pager = WorkingAttentionPager(tmp_path / "activity", resident_budget_bytes=MIB,
                                  scratch_budget_bytes=0, device_tile_budget_bytes=MIB,
                                  resource_policy=policy, page_tokens=4)
    statistic = torch.arange(8, dtype=torch.float32).reshape(2, 4)[:, ::2]
    saved = SavedActivityTensor(pager, statistic)
    key, value = (pager.sequence(statistic[:, None, :], axis=1) for _ in range(2))
    cache = _ConnectedInferenceCache(
        1, ("same frontier",),
        [[_WorkspaceInferenceChunk(saved, statistic, statistic)], []],
        [[_AttentionInferenceCache(key, value)], [None]],
        [(statistic, None, None), (None, statistic, None)], [statistic, statistic],
        [None, None],
    )
    try:
        yield cache, statistic, pager, policy
    finally:
        cache.nested[:] = [None, None]
        cache.close()
        pager.close()
        with ledger._transaction() as db:
            assert db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0] == 0


def test_one_exact_admission_covers_independent_dense_copies_and_shared_pages(frontier):
    cache, statistic, pager, policy = frontier
    offered = []

    def reserve(size, label):
        lease = policy.reserve_ram(size, label)
        offered.append((size, label, lease))
        return lease

    fork = fork_mini_connected_lookahead_cache(cache, reserve)
    try:
        # Ten regional containers: 6,144 B including the Root. Six
        # occurrences of a four-element strided float32 statistic: 96 B.
        assert [(size, label) for size, label, _ in offered] == [(6240, "lookahead connected cache copy")]
        assert fork.leases == [offered[0][2]]
        assert offered[0][2]._lease.allocated
        copied = fork.cache
        assert (copied.length, copied.signature, copied.nested) == (cache.length, cache.signature, [None, None])
        chunk = copied.workspace[0][0]
        stats = (chunk.mass, chunk.weighted_values, copied.temporal[0][0], copied.temporal[1][1], *copied.hidden_sum)
        assert all(value.dtype == torch.float32 and torch.equal(value, statistic) for value in stats)
        assert len({statistic.data_ptr(), *(item.data_ptr() for item in stats)}) == 7
        original_chunk, original_layer = cache.workspace[0][0], cache.attention[0][0]
        layer = copied.attention[0][0]
        for source, sibling in [(original_chunk.queries, chunk.queries),
                                (original_layer.key, layer.key), (original_layer.value, layer.value)]:
            assert sibling is not source and sibling.pages == source.pages
            assert all(pager._pages[page].references == 2 for page in source.pages)
    finally:
        fork.close()
    assert all(page.references == 1 for page in pager._pages.values())


@pytest.mark.parametrize("unverifiable", ["nested", "opaque"])
def test_unknown_or_nested_cache_refuses_before_reserving(frontier, unverifiable):
    cache, statistic, _, policy = frontier
    if unverifiable == "nested":
        cache.nested[0] = cache
    else:
        cache.hidden_sum[0] = object()
    offered = []

    def reserve(size, label):
        offered.append(size)
        return policy.reserve_ram(size, label)

    try:
        with pytest.raises(ValueError):
            fork_mini_connected_lookahead_cache(cache, reserve)
    finally:
        cache.nested[0] = None
        cache.hidden_sum[0] = statistic
    assert not offered


@pytest.mark.parametrize("drift", ["replace", "write"])
def test_drift_during_real_admission_refuses_before_sharing_any_activity(frontier, drift):
    cache, statistic, pager, policy = frontier
    offered = []

    def reserve(size, label):
        lease = policy.reserve_ram(size, label)
        offered.append(lease)
        if drift == "replace":
            cache.hidden_sum[0] = statistic.clone()
        else:
            statistic.add_(7)
        return lease

    with pytest.raises(ValueError, match="changed"):
        fork_mini_connected_lookahead_cache(cache, reserve)
    assert len(offered) == 1 and not offered[0]._lease.allocated
    assert all(page.references == 1 for page in pager._pages.values())


def test_refused_retirement_keeps_the_real_lease_on_the_exact_cache_fork(frontier, monkeypatch):
    cache, _, pager, policy = frontier
    mark_failure, release_failure = InterruptedError("allocation interrupted"), OSError("retirement not acknowledged")
    offered = []

    def reserve(size, label):
        lease = policy.reserve_ram(size, label)
        offered.append((lease, lease.release))

        def fail_mark(actual):
            raise mark_failure

        def fail_release():
            raise release_failure

        monkeypatch.setattr(lease, "mark_allocated", fail_mark)
        monkeypatch.setattr(lease, "release", fail_release)
        return lease

    with pytest.raises(InterruptedError) as caught:
        fork_mini_connected_lookahead_cache(cache, reserve)
    assert caught.value is mark_failure
    lease, release = offered[0]
    owner = caught.value.cache_fork_retirement_owner
    assert caught.value.retirement_owner is owner and caught.value.cache_fork_cleanup_error is release_failure
    assert not owner.closed and owner.leases == [lease]
    assert all(page.references == 1 for page in pager._pages.values())
    monkeypatch.setattr(lease, "release", release)
    owner.close()
    assert owner.closed and not owner.leases


def test_failed_native_sibling_is_not_retired_without_its_combined_lease(frontier, monkeypatch):
    cache, statistic, pager, policy = frontier
    first_layer = cache.attention[0][0]
    pager.page_tokens = 1
    for value in (first_layer.key, first_layer.value):
        value.append(statistic[:, None, :])
    cache.length = 2
    first, last = first_layer.key.pages
    retain, release = pager.retain_page, pager.release_page
    denied, cleanup = InterruptedError("retaining the second page stopped"), OSError("first page release refused")
    offered = []

    def reserve(size, label):
        lease = policy.reserve_ram(size, label)
        offered.append(lease)
        return lease

    def retain_until_last(identifier):
        if identifier == last:
            raise denied
        retain(identifier)

    def release_except_first(identifier):
        if identifier == first:
            raise cleanup
        release(identifier)

    with monkeypatch.context() as fault:
        fault.setattr(pager, "retain_page", retain_until_last)
        fault.setattr(pager, "release_page", release_except_first)
        with pytest.raises(InterruptedError) as caught:
            fork_mini_connected_lookahead_cache(cache, reserve)
        assert caught.value is denied and caught.value.cache_fork_cleanup_error is cleanup
        owner = caught.value.cache_fork_retirement_owner
        assert caught.value.retirement_owner is owner and owner.leases == offered
        assert first_layer.key.pages == [first, last] and pager._pages[first].references == 2
    owner.close()
    assert owner.closed and all(page.references == 1 for page in pager._pages.values())
