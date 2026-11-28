import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_table_layout import BasicTableDeclaration
from omni_core.mini_littlebit import MiniLayout
from omni_core.mini_littlebit_learning import MiniQATLinear, MiniQATPath
from omni_core.mini_littlebit_state import freeze_mini_training_state
from omni_core.mini_paged_owner import MiniPagedProjection
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture
def table_pager(tmp_path, monkeypatch):
    monkeypatch.setattr(ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _: GIB))
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
                            shared_storage_pool_bytes=8 * MIB,
                            shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
                            execution_device="cpu")
    pager = NativeCorePager(tmp_path / "tables", cpu_hot_bytes=0, resource_policy=policy)
    try:
        yield pager
    finally:
        pager.close()


def _f32(values):
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def _path(*values):
    return MiniQATPath(*map(_f32, values))


def _embedding(pager):
    from omni_core.mini_native_tables import MiniNativeEmbedding

    layout = MiniLayout(3, 2, (1,))
    state = MiniQATLinear(_path([2, 3, 4], [1, .5], [2], [[.01], [-.01], [.01]], [[1, -1]]))
    owner = MiniPagedProjection(pager, name="table.owner", layout=layout,
                               streams=freeze_mini_training_state(layout, state))
    return MiniNativeEmbedding(owner, BasicTableDeclaration("table", "embedding", 3, 2, 1., 1))


def _codebook(pager):
    from omni_core.mini_native_tables import MiniNativeColumnCodebook

    layout = MiniLayout(2, 3, (1, 1))
    state = MiniQATLinear(_path([1, 2], [1, 1, .5], [2], [[1], [-1]], [[.01, .01, -.01]]),
                          _path([1, 1], [.5, .5, 1], [2], [[1], [1]], [[1, 1, -1]]))
    owner = MiniPagedProjection(pager, name="codes.projection", layout=layout,
                               streams=freeze_mini_training_state(layout, state))
    return MiniNativeColumnCodebook(owner, BasicTableDeclaration("codes", "column-codebook", 3, 2, 1.))


def test_paged_embedding_uses_declared_row_order_and_fixed_padding(table_pager):
    table = _embedding(table_pager)
    assert tuple(table.parameters()) == ()
    assert tuple(table._modules) == ("owner",)
    table_pager.evict(table.owner)
    with torch.inference_mode():
        ids = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32).T
        assert not ids.is_contiguous()
        torch.testing.assert_close(table(ids), _f32([[[4, -2], [0, 0]], [[8, -4], [4, -2]]]))
    with torch.no_grad():
        torch.testing.assert_close(table(torch.tensor(1)), _f32([0, 0]))
        assert table(torch.empty((2, 0), dtype=torch.long)).shape == (2, 0, 2)
        with pytest.raises(IndexError):
            table(torch.tensor([-1]))
        with pytest.raises(ValueError):
            table(torch.tensor([1.]))


def test_accelerated_embedding_reuses_only_current_gather_rows(table_pager, monkeypatch):
    from omni_core import mini_native_tables

    table = _embedding(table_pager)
    table_pager.evict(table.owner)
    calls = []
    original = mini_native_tables._packed_entry

    def counted(projection, paths, index, *, embedding):
        calls.append(index)
        return original(projection, paths, index, embedding=embedding)

    monkeypatch.setattr(mini_native_tables, "_packed_entry", counted)
    ids = torch.tensor([[0, 2, 1, 0], [2, 1, 0, 2], [1, 0, 2, 1]], dtype=torch.int32).T
    assert not ids.is_contiguous()
    with torch.inference_mode(), acceleration_scope(False):
        expected = table(ids)
    assert calls == [0, 2, 2, 0, 0, 2, 0, 2]
    for _ in range(2):
        calls.clear()
        with torch.inference_mode(), acceleration_scope(True):
            actual = table(ids)
        assert calls == [0, 2]
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("denied_stage", ["lookup", "snapshot"])
def test_optional_embedding_scratch_denial_uses_ordinary_lookup(table_pager, monkeypatch, denied_stage):
    table = _embedding(table_pager)
    ids = torch.tensor([0, 1, 2, 0, 2, 1, 0, 2])
    with torch.no_grad(), acceleration_scope(False):
        expected = table(ids)

    policy = table_pager.shared_resource_policy
    original, attempts = policy.reserve_ram, []

    def reserve(amount, purpose, **kwargs):
        if purpose == "Mini packed table lookup and output":
            attempts.append(kwargs.get("_optional_coalesced", False))
            if attempts[-1] and denied_stage == "lookup":
                raise NeuralStateResourcePause("combined lookup denied", {})
        if purpose == "Mini packed inference admission" and attempts[-1] and denied_stage == "snapshot":
            raise NeuralStateResourcePause("snapshot does not fit with optional lookup scratch", {})
        return original(amount, purpose, **kwargs)

    monkeypatch.setattr(policy, "reserve_ram", reserve)
    with torch.no_grad(), acceleration_scope(True):
        actual = table(ids)
    assert attempts == [True, False]
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_embedding_admits_bounded_reuse_for_seeded_multifactor_tables(table_pager, monkeypatch):
    from omni_core.mini_native_tables import MiniNativeEmbedding

    entries, width, rank = 257, 11, 2
    layout = MiniLayout(entries, width, (rank, rank))
    rng = torch.Generator(device="cpu").manual_seed(421)

    def factors():
        return MiniQATPath(*(torch.randn(shape, generator=rng) for shape in (
            (entries,), (width,), (rank,), (entries, rank), (rank, width))))

    owner = MiniPagedProjection(table_pager, name="seeded.owner", layout=layout,
        streams=freeze_mini_training_state(layout, MiniQATLinear(factors(), factors())))
    table = MiniNativeEmbedding(owner, BasicTableDeclaration("seeded", "embedding", entries, width, 1., 0))
    policy = table_pager.shared_resource_policy
    original, admission = policy.reserve_ram, []

    def reserve(amount, purpose, **kwargs):
        if purpose == "Mini packed table lookup and output":
            admission.append((amount, kwargs.get("_optional_coalesced", False)))
        return original(amount, purpose, **kwargs)

    monkeypatch.setattr(policy, "reserve_ram", reserve)
    repeated = torch.cat((torch.randperm(entries, generator=rng), torch.tensor([1, 0, 256, 1])))
    extras = []
    for ids in (repeated[:2], repeated.repeat(2), repeated.repeat(4)):
        with torch.inference_mode(), acceleration_scope(False):
            expected = table(ids)
        with torch.inference_mode(), acceleration_scope(True):
            actual = table(ids)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        ((ordinary, _), (candidate, optional)) = admission[-2:]
        assert optional == (ids.numel() > 2)
        extras.append(candidate - ordinary)
    assert extras[0] == 0
    assert 0 < extras[1] == extras[2] <= 64 * 1024


def test_paged_codebook_scores_transposed_columns_and_breaks_exact_ties_by_id(table_pager):
    table = _codebook(table_pager)
    assert tuple(table.parameters()) == ()
    assert tuple(table._modules) == ("projection",)
    table_pager.evict(table.projection)
    with torch.inference_mode(), acceleration_scope(True):
        query = _f32([[1, 3], [2, -3]]).T
        ids = torch.tensor([[2, 1, 2]]).expand(4, -1)
        torch.testing.assert_close(table(ids), _f32([[[-3, 0], [3, -3], [-3, 0]]]).expand(4, -1, -1))
        torch.testing.assert_close(table.squared_norms(), _f32([18, 18, 9]))
        torch.testing.assert_close(table.scores(query), _f32([[-24, -24, -15], [18, 18, -27]]))
        assert table.nearest_indices(query).tolist() == [2, 0]
        assert table.nearest_indices(query[:0]).shape == (0,)
        assert table.scores(query.reshape(1, 2, 2)).shape == (1, 2, 3)


def test_accelerated_codebook_contracts_each_repeated_column_once_per_gather(table_pager, monkeypatch):
    from omni_core import mini_native_tables

    table = _codebook(table_pager)
    table_pager.evict(table.projection)
    ids = torch.tensor([[2, 1, 0]]).expand(4, -1)
    calls = []
    original = mini_native_tables._packed_entry

    def counted(projection, paths, index, *, embedding):
        calls.append((index, embedding))
        return original(projection, paths, index, embedding=embedding)

    monkeypatch.setattr(mini_native_tables, "_packed_entry", counted)
    with torch.inference_mode(), acceleration_scope(False):
        expected = table(ids)
    assert calls == [(2, False), (1, False), (0, False)] * 4
    for _ in range(2):
        calls.clear()
        with torch.inference_mode(), acceleration_scope(True):
            actual = table(ids)
        assert calls == [(2, False), (1, False), (0, False)]
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_codebook_requires_finite_activity_of_its_declared_width(table_pager):
    table = _codebook(table_pager)
    with torch.no_grad():
        with pytest.raises(ValueError):
            table.scores(None)
        with pytest.raises(ValueError):
            table.nearest_indices(_f32([[1, 2, 3]]))
        with pytest.raises(ValueError):
            table.scores(_f32([[float("nan"), 2]]))


def test_empty_table_reads_do_not_bypass_exclusive_paged_owner(table_pager):
    table = _embedding(table_pager)
    with table.owner.update(pager=table_pager, expected_revision=0), torch.no_grad():
        with pytest.raises(RuntimeError, match="active"):
            table(torch.empty(0, dtype=torch.int64))


def test_no_grad_gather_does_not_keep_lookup_scratch_in_learning_transaction(table_pager):
    from omni_core.mini_native_linear import mini_owner_learning

    table = _embedding(table_pager)
    ledger = table_pager.shared_resource_policy.shared_ledger

    def pending():
        with ledger._transaction() as db:
            return db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0]

    with mini_owner_learning(table_pager, ((table.owner, 0),)), torch.no_grad():
        initial = pending()
        torch.testing.assert_close(table(torch.tensor([0])), _f32([[4, -2]]))
        assert pending() == initial


def test_embedding_qat_repeated_ids_accumulate_gradient_but_padding_never_does(table_pager):
    from omni_core.mini_native_linear import mini_owner_learning

    table = _embedding(table_pager)
    ids = torch.tensor([1, 2, 2, 1, 1, 1, 1, 1])
    expected = _f32([[0, 0], [8, -4], [8, -4], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])
    with pytest.raises(RuntimeError, match="learning scope"):
        table(torch.tensor([2]))
    with torch.no_grad(), acceleration_scope(True):
        assert torch.equal(table(ids), expected)
    with mini_owner_learning(table_pager, ((table.owner, 0),)) as (transaction,), acceleration_scope(True):
        state = transaction.training_state
        result = table(ids)
        torch.testing.assert_close(result, expected)
        result.sum().backward()
        torch.testing.assert_close(state.primary.h.grad, _f32([0, 0, 2]))
        torch.testing.assert_close(state.primary.g.grad, _f32([16, -16]))
        assert state.primary.u.grad.ne(0).flatten().tolist() == [False, False, True]
        with torch.no_grad():
            state.primary.h.sub_(state.primary.h.grad * .5)
        transaction.publish()
    with torch.no_grad(), acceleration_scope(True):
        expected[1:3] = _f32([[6, -3], [6, -3]])
        assert torch.equal(table(ids), expected)


def test_codebook_qat_scores_differentiate_input_and_both_factor_paths(table_pager):
    from omni_core.mini_native_linear import mini_owner_learning

    table, query = _codebook(table_pager), _f32([[1, 2]]).requires_grad_()
    with mini_owner_learning(table_pager, ((table.projection, 0),)) as (transaction,):
        state = transaction.training_state
        score = table.scores(query)
        torch.testing.assert_close(score, _f32([[-24, -24, -15]]))
        score[0, 0].backward()
        torch.testing.assert_close(query.grad, _f32([[6, -6]]))
        torch.testing.assert_close(state.primary.g.grad, _f32([-48, 0, 0]))
        torch.testing.assert_close(state.residual.g.grad, _f32([12, 0, 0]))
        with torch.no_grad():
            # An active update must use its own factor view, not re-enter a
            # packed read while the owner's publication is still reserved.
            state.primary.g[2] = 0.
            torch.testing.assert_close(table.squared_norms(), _f32([18, 18, 8]))
            assert table.nearest_indices(query).tolist() == [2]


def test_column_gather_backpropagates_only_to_selected_column_factors(table_pager):
    from omni_core.mini_native_linear import mini_owner_learning

    table = _codebook(table_pager)
    with mini_owner_learning(table_pager, ((table.projection, 0),)) as (transaction,):
        state = transaction.training_state
        table(torch.tensor([2, 2])).sum().backward()
        torch.testing.assert_close(state.primary.g.grad, _f32([0, 0, 4]))
        torch.testing.assert_close(state.residual.g.grad, _f32([0, 0, -8]))
        assert state.primary.v.grad.ne(0).flatten().tolist() == [False, False, True]
