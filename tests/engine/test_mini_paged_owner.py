from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

from omni_core.bounded_tensor_io import BoundedTensorFile
from omni_core.mini_littlebit import MiniLayout
from omni_core.mini_littlebit_learning import MiniQATLinear, MiniQATPath
from omni_core.mini_littlebit_state import freeze_mini_training_state
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


LAYOUT = MiniLayout(2, 3, (1,))
INPUT = (2, 1, 4)


def initial_streams():
    make = lambda values: torch.tensor(values, dtype=torch.float32)
    path = MiniQATPath(make([2, 3]), make([1, 1, .5]), make([2]),
                       make([[1], [-1]]), make([[1, -1, 1]]))
    return freeze_mini_training_state(LAYOUT, MiniQATLinear(path, bias=make([1, -2])))


@pytest.fixture
def resources(tmp_path, monkeypatch):
    # Keep the application's real statfs/ledger admission, with a test-sized
    # disk safety margin independent of the host's full-capacity drive policy.
    monkeypatch.setattr(ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _: GIB))
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
                            shared_storage_pool_bytes=8 * MIB,
                            shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
                            execution_device="cpu")
    pagers = []

    def allocate(name, *, hot_bytes=0):
        pager = NativeCorePager(tmp_path / name, cpu_hot_bytes=hot_bytes,
                                resource_policy=policy, chunk_bytes=8)
        pagers.append(pager)
        return pager

    yield allocate
    for pager in reversed(pagers):
        pager.close()
    with policy.shared_ledger._transaction() as db:
        assert db.execute("SELECT count(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0] == 0


def owner(pager, name="mini.projection"):
    from omni_core.mini_paged_owner import MiniPagedProjection

    return MiniPagedProjection(pager, name=name, layout=LAYOUT,
                               has_bias=True, streams=initial_streams())


def flip_middle_factor(update):
    with torch.no_grad():
        update.training_state.primary.v[0, 1] = 1


def test_cold_component_reopens_paired_streams_under_the_exact_pager(tmp_path, resources):
    from omni_core.mini_paged_owner import MiniPagedProjection

    pager = resources("operational-pages")
    projection = owner(pager)
    assert tuple(projection.parameters()) == ()
    assert not hasattr(projection, "weight")
    assert pager.status()["cpuMappedLogicalBytes"] == 70
    assert projection.forward(INPUT, pager=pager) == (13., -20.)
    with projection.update(pager=pager, expected_revision=0) as update:
        flip_middle_factor(update)
        update.publish()
    checkpoint = tmp_path / "mini.safetensors"
    projection.save(checkpoint, pager=pager)
    pager.cool_to_budget(0)
    pager.flush()
    pager.retire(projection)
    assert pager.status()["registeredPackedOwners"] == 0

    cold = resources("reopened-pages")
    reopened = MiniPagedProjection.reopen(checkpoint, pager=cold, name="mini.projection",
                                           layout=LAYOUT, has_bias=True)
    assert reopened.revision == 1
    assert cold.status()["cpuHeapBytes"] == 0
    assert cold.status()["cpuMappedLogicalBytes"] == 70
    with pytest.raises(ValueError, match="same.*pager"):
        reopened.forward(INPUT, pager=pager)
    assert reopened.forward(INPUT, pager=cold) == (21., -32.)
    with reopened.update(pager=cold, expected_revision=1) as update:
        assert update.training_state.primary.v.tolist() == [[1., 1., 1.]]
        assert update.training_state.bias.tolist() == [1., -2.]


def test_staged_update_is_exclusive_and_old_snapshot_is_immutable(resources):
    pager = resources("pages")
    projection = owner(pager)
    with projection.inference(pager=pager) as snapshot:
        assert snapshot.revision == 0
        assert snapshot.projection.forward(INPUT) == (12., -18.)
        assert snapshot.bias == (1., -2.)
        with pytest.raises(FrozenInstanceError):
            snapshot.revision = 999

    with ThreadPoolExecutor(max_workers=1) as worker:
        with projection.update(pager=pager, expected_revision=0) as update:
            flip_middle_factor(update)
            update.publish()
            assert projection.revision == 0
            reader = worker.submit(projection.forward, INPUT, pager=pager)
            with pytest.raises(RuntimeError, match="active"):
                reader.result(timeout=2)
    assert projection.revision == 1
    assert snapshot.projection.forward(INPUT) == (12., -18.)
    assert projection.forward(INPUT, pager=pager) == (21., -32.)
    with pytest.raises(RuntimeError, match="stale"):
        with projection.update(pager=pager, expected_revision=0):
            pytest.fail("stale revision opened an update")
    with pytest.raises(RuntimeError, match="active"):
        update.publish()


def test_exception_after_staging_publishes_neither_stream(resources):
    pager = resources("pages")
    projection = owner(pager)
    with pytest.raises(InterruptedError, match="cancelled"):
        with projection.update(pager=pager, expected_revision=0) as update:
            flip_middle_factor(update)
            update.publish()
            raise InterruptedError("cancelled")
    assert projection.revision == 0
    assert projection.forward(INPUT, pager=pager) == (13., -20.)
    with projection.update(pager=pager, expected_revision=0) as update:
        assert update.training_state.primary.v.tolist() == [[1., -1., 1.]]


def test_partial_live_copy_failure_restores_both_streams(resources, monkeypatch):
    pager = resources("pages")
    projection = owner(pager)
    real_copy = projection._copy_stream

    def fail_after_second_copy(name, target, value):
        real_copy(name, target, value)
        if name == "_mini_fp32_masters":
            raise OSError("lost write acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(projection, "_copy_stream", fail_after_second_copy)
        with pytest.raises(OSError, match="lost write acknowledgement"):
            with projection.update(pager=pager, expected_revision=0) as update:
                flip_middle_factor(update)
                update.publish()
    assert projection.revision == 0
    assert projection.forward(INPUT, pager=pager) == (13., -20.)
    with projection.update(pager=pager, expected_revision=0) as update:
        assert update.training_state.primary.v.tolist() == [[1., -1., 1.]]


def test_group_publishes_in_call_order_after_all_owners_are_staged(resources):
    from omni_core.mini_paged_owner import mini_group_update

    pager = resources("pages")
    attention, forest = owner(pager, "mini.attention"), owner(pager, "mini.forest")
    base_epoch = pager.learning_revision
    with mini_group_update(pager, ((forest, 0), (attention, 0))) as (forest_step, attention_step):
        assert pager.status()["pinnedOwners"] == 2
        flip_middle_factor(forest_step)
        forest_step.publish()
        with torch.no_grad():
            attention_step.training_state.bias[0] = 4
        attention_step.publish()
        assert (attention.revision, forest.revision) == (0, 0)
        assert pager.learning_revision == base_epoch
        for projection in (attention, forest):
            with pytest.raises(RuntimeError, match="active"):
                projection.forward(INPUT, pager=pager)

    assert (attention.revision, forest.revision) == (1, 1)
    assert attention.forward(INPUT, pager=pager) == (16., -20.)
    assert forest.forward(INPUT, pager=pager) == (21., -32.)
    assert pager.learning_revision > base_epoch
    assert pager.status()["pinnedOwners"] == 0


def test_group_last_live_copy_failure_restores_every_owner_and_pager_epoch(resources, monkeypatch):
    from omni_core.mini_paged_owner import mini_group_update

    pager = resources("pages")
    attention, forest = owner(pager, "mini.attention"), owner(pager, "mini.forest")
    owners = (attention, forest)
    before = tuple({k: v.clone() for k, v in projection.state_dict().items()} for projection in owners)
    mutation_epoch, learning_epoch = pager.mutation_revision, pager.learning_revision
    real_copy = forest._copy_stream

    def refuse_last_write(name, target, value):
        real_copy(name, target, value)
        if name == "_mini_packed_bias":
            assert not torch.equal(attention.state_dict()["_mini_packed_weights"], before[0]["_mini_packed_weights"])
            assert pager.status()["pinnedOwners"] == 2
            assert (attention.revision, forest.revision) == (0, 0)
            assert pager.mutation_revision == mutation_epoch
            assert pager.learning_revision == learning_epoch
            for projection in owners:
                with pytest.raises(RuntimeError, match="active"):
                    projection.forward(INPUT, pager=pager)
                with pytest.raises(RuntimeError, match="loaded"):
                    pager.pin_cpu_source(projection, expected_name=projection._name,
                                         expected_policy=pager.shared_resource_policy)
            raise OSError("last write was refused")

    with monkeypatch.context() as patch:
        patch.setattr(forest, "_copy_stream", refuse_last_write)
        with pytest.raises(OSError, match="last write was refused"):
            with mini_group_update(pager, ((attention, 0), (forest, 0))) as updates:
                for update in updates:
                    flip_middle_factor(update)
                    update.publish()

    assert pager.mutation_revision == mutation_epoch
    assert pager.learning_revision == learning_epoch
    assert pager.status()["pinnedOwners"] == 0
    for projection, streams in zip(owners, before, strict=True):
        assert projection.revision == 0
        assert projection.forward(INPUT, pager=pager) == (13., -20.)
        for name, value in projection.state_dict().items():
            assert torch.equal(value, streams[name])


def test_group_rejects_duplicate_cross_pager_and_stale_members_before_staging(resources):
    from omni_core.mini_paged_owner import mini_group_update

    pager, other = resources("pages"), resources("other-pages")
    attention, forest = owner(pager, "mini.attention"), owner(pager, "mini.forest")
    foreign = owner(other)
    for selection, error, reason in (
        (((attention, 0), (attention, 0)), ValueError, "duplicate"),
        (((attention, 0), (foreign, 0)), ValueError, "same.*pager"),
        (((attention, 0), (forest, 1)), RuntimeError, "stale"),
    ):
        with pytest.raises(error, match=reason):
            with mini_group_update(pager, selection):
                pytest.fail("invalid group opened a stage")
        assert pager.status()["pinnedOwners"] == other.status()["pinnedOwners"] == 0
    with mini_group_update(pager, ((attention, 0), (forest, 0))):
        assert pager.status()["pinnedOwners"] == 2


def test_group_reservation_callback_cannot_mutate_a_later_owner(resources, monkeypatch):
    from omni_core.mini_paged_owner import mini_group_update

    pager = resources("pages")
    attention, forest = owner(pager, "mini.attention"), owner(pager, "mini.forest")
    policy = pager.shared_resource_policy
    reserve = policy.reserve_ram

    def try_mutation(size, operation):
        if operation == "Mini master update admission":
            assert pager.status()["pinnedOwners"] == 2
            forest.state_dict()["_mini_fp32_masters"][0] ^= 1
        return reserve(size, operation)

    with monkeypatch.context() as patch:
        patch.setattr(policy, "reserve_ram", try_mutation)
        with pytest.raises(RuntimeError, match="read-only"):
            with mini_group_update(pager, ((attention, 0), (forest, 0))):
                pytest.fail("a reservation callback mutated a peer owner")
    assert pager.status()["pinnedOwners"] == 0
    with mini_group_update(pager, ((attention, 0), (forest, 0))) as (_, forest_step):
        assert forest_step.training_state.primary.v.tolist() == [[1., -1., 1.]]


def test_group_unacknowledged_lease_restores_all_owners(resources, monkeypatch):
    from omni_core.mini_paged_owner import mini_group_update

    pager = resources("pages")
    attention, forest = owner(pager, "mini.attention"), owner(pager, "mini.forest")
    policy = pager.shared_resource_policy
    reserve = policy.reserve_ram
    admission_order = []

    @contextmanager
    def refuse_first_lease_acknowledgement(size, operation):
        entry = object()
        if operation == "Mini master update admission":
            admission_order.append(entry)
        with reserve(size, operation) as lease:
            yield lease
        if admission_order and admission_order[0] is entry:
            assert len(admission_order) == 2
            assert pager.status()["pinnedOwners"] == 2
            assert (attention.revision, forest.revision) == (0, 0)
            raise OSError("lost group resource acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "reserve_ram", refuse_first_lease_acknowledgement)
        with pytest.raises(OSError, match="lost group resource acknowledgement"):
            with mini_group_update(pager, ((attention, 0), (forest, 0))) as updates:
                for update in updates:
                    flip_middle_factor(update)
                    update.publish()

    assert pager.status()["pinnedOwners"] == 0
    for projection in (attention, forest):
        assert projection.revision == 0
        assert projection.forward(INPUT, pager=pager) == (13., -20.)
        with projection.update(pager=pager, expected_revision=0) as step:
            assert step.training_state.primary.v.tolist() == [[1., -1., 1.]]


def test_group_stays_unreadable_and_rolls_back_on_pin_retirement_failure(resources, monkeypatch):
    from omni_core.mini_paged_owner import mini_group_update

    pager = resources("pages")
    attention, forest = owner(pager, "mini.attention"), owner(pager, "mini.forest")
    with monkeypatch.context() as patch:
        with pytest.raises(OSError, match="lost pin retirement acknowledgement"):
            with mini_group_update(pager, ((attention, 0), (forest, 0))) as updates:
                for update in updates:
                    flip_middle_factor(update)
                    update.publish()
                pin, = pager._owners[forest].cpu_source_pins
                close = pin.close

                def refuse_acknowledgement():
                    try:
                        with pytest.raises(RuntimeError, match="loaded"):
                            with pager.pin_cpu_source(attention, expected_name="mini.attention",
                                                      expected_policy=pager.shared_resource_policy):
                                pass
                    finally:
                        close()
                    raise OSError("lost pin retirement acknowledgement")

                patch.setattr(pin, "close", refuse_acknowledgement)
    assert pager.status()["pinnedOwners"] == 0
    for projection in (attention, forest):
        assert projection.revision == 0
        assert projection.forward(INPUT, pager=pager) == (13., -20.)


def test_modified_live_packed_source_is_rejected_before_input_is_consumed(resources):
    pager = resources("pages")
    projection = owner(pager)
    # The state view still has canonical geometry and plausible sign bits.
    projection.state_dict()["_mini_packed_weights"][-1] ^= 1

    def input_values():
        pytest.fail("input was consumed before the admitted source was authenticated")
        yield 0

    with pytest.raises(ValueError, match="integrity"):
        projection.forward(input_values(), pager=pager)
    assert pager.status()["pinnedOwners"] == 0


def test_inference_does_not_read_the_separate_fp32_stream(resources):
    pager = resources("pages")
    projection = owner(pager)
    projection.state_dict()["_mini_fp32_masters"][0] ^= 1
    assert projection.forward(INPUT, pager=pager) == (13., -20.)
    with pytest.raises(ValueError, match="integrity"):
        with projection.update(pager=pager, expected_revision=0):
            pytest.fail("a modified master stream was admitted for learning")


def test_live_masters_are_readonly_during_update_admission(resources, monkeypatch):
    pager = resources("pages")
    projection = owner(pager)
    policy = pager.shared_resource_policy
    reserve = policy.reserve_ram

    def try_mutation(size, operation):
        if operation == "Mini master update admission":
            projection.state_dict()["_mini_fp32_masters"][0] ^= 1
        return reserve(size, operation)

    with monkeypatch.context() as patch:
        patch.setattr(policy, "reserve_ram", try_mutation)
        with pytest.raises(RuntimeError, match="read-only"):
            with projection.update(pager=pager, expected_revision=0):
                pytest.fail("a callback mutated the live source")
    assert pager.status()["pinnedOwners"] == 0
    with projection.update(pager=pager, expected_revision=0) as update:
        assert torch.equal(update.training_state.primary.h, torch.tensor([2., 3.]))


def test_unacknowledged_update_lease_does_not_publish(resources, monkeypatch):
    pager = resources("pages")
    projection = owner(pager)
    policy = pager.shared_resource_policy
    reserve = policy.reserve_ram

    @contextmanager
    def refuse_acknowledgement(size, operation):
        with reserve(size, operation) as lease:
            yield lease
        if operation == "Mini master update admission":
            raise OSError("lost resource acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "reserve_ram", refuse_acknowledgement)
        with pytest.raises(OSError, match="lost resource acknowledgement"):
            with projection.update(pager=pager, expected_revision=0) as update:
                flip_middle_factor(update)
                update.publish()
    assert projection.revision == 0
    assert projection.forward(INPUT, pager=pager) == (13., -20.)
    with projection.update(pager=pager, expected_revision=0) as update:
        assert update.training_state.primary.v.tolist() == [[1., -1., 1.]]


def test_corrupted_component_never_becomes_an_admitted_owner(tmp_path, resources):
    from omni_core.mini_paged_owner import MiniPagedProjection

    pager = resources("pages")
    projection = owner(pager)
    checkpoint = tmp_path / "mini.safetensors"
    projection.save(checkpoint, pager=pager)
    spec = BoundedTensorFile(checkpoint).specs["_mini_fp32_masters"]
    with Path(checkpoint).open("r+b") as target:
        target.seek(spec.offset)
        target.write(b"\x01")  # changes master without changing rounded inference
    cold = resources("reopened-pages")
    with pytest.raises(ValueError, match="integrity"):
        MiniPagedProjection.reopen(checkpoint, pager=cold, name="mini.projection",
                                   layout=LAYOUT, has_bias=True)
    assert cold.status()["registeredPackedOwners"] == 0
