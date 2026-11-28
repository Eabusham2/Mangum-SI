import math
import struct

import pytest
import torch

from omni_core.basic_gain_layout import BasicRmsDeclaration, BasicScalarDeclaration
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture
def pager(tmp_path, monkeypatch):
    monkeypatch.setattr(ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _: GIB))
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
        shared_storage_pool_bytes=8 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        execution_device="cpu")
    core = NativeCorePager(tmp_path / "core", cpu_hot_bytes=0, resource_policy=policy, chunk_bytes=8)
    try:
        yield core
    finally:
        core.close()


def half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def test_vector_inference_reads_exact_cold_fp16_and_not_fp32_master(pager):
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="role.owner", initial=(1.0002, -0.0, -1.25))
    assert pager.status()["cpuMappedLogicalBytes"] == 18
    assert pager.status()["cpuHeapBytes"] == 0
    assert not tuple(owner.parameters())
    raw = {name: value.numpy().tobytes() for name, value in owner.named_buffers()}
    assert raw == {"_mini_fp16_values": struct.pack("<3e", 1., -0., -1.25),
                   "_mini_fp32_masters": struct.pack("<3f", 1.0002, -0., -1.25)}
    pager.cool_to_budget(0)
    with owner.inference(pager=pager) as source:
        assert source.values == (1., -0., -1.25)
        assert math.copysign(1, source.values[1]) == -1
        assert source.revision == 0


def test_bad_vector_initial_values_do_not_admit_partial_owner(pager):
    from omni_core.mini_paged_vector import MiniPagedVector

    for values in ((), (1,), [1.], (float("nan"),), (65520.,)):
        with pytest.raises(ValueError):
            MiniPagedVector(pager, name="role.owner", initial=values)
    assert pager.status()["registeredPackedOwners"] == 0


def test_vector_qat_uses_exact_half_forward_with_full_precision_master_gradient():
    from omni_core.mini_paged_vector import mini_qat_vector

    state = torch.tensor([1.0002, -0.0, -.5012], dtype=torch.float32, requires_grad=True)
    values = mini_qat_vector(state)
    assert values.tolist() == [1., -0., half(-.5012)]
    assert values.signbit().tolist() == [False, True, True]
    derivative = torch.full_like(values, 1e-8)
    values.backward(derivative)
    assert torch.equal(state.grad, derivative)


def test_rms_gain_preserves_basic_identity_plus_continuous_half_offsets(pager):
    from omni_core.mini_native_gains import MiniNativeRMSNorm
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="rms.scale_delta.owner", initial=(.0317, -.0735))
    rms = MiniNativeRMSNorm(owner, BasicRmsDeclaration("rms", 2, 0.5))
    assert dict(rms.named_modules())["scale_delta.owner"] is owner
    assert not tuple(rms.parameters())
    with pytest.raises(RuntimeError, match="learning scope"):
        rms(torch.tensor([1., 2.]))
    with torch.inference_mode():
        activity = torch.tensor([[1., 2.], [-1., 2.], [3., 4.]]).t().contiguous().t()
        actual = rms(activity)
        expected = torch.tensor([[1 * (1 + half(.0317)) / math.sqrt(3), 2 * (1 + half(-.0735)) / math.sqrt(3)],
                                 [-1 * (1 + half(.0317)) / math.sqrt(3), 2 * (1 + half(-.0735)) / math.sqrt(3)],
                                 [3 * (1 + half(.0317)) / math.sqrt(13), 4 * (1 + half(-.0735)) / math.sqrt(13)]])
        torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="width|activity"):
            rms(torch.zeros((2, 3)))


def test_scalar_gain_tanh_uses_fixed_base_plus_sum_of_stored_half_corrections(pager):
    from omni_core.mini_native_gains import MiniNativeScalar
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="residual.levels.owner", initial=(.0317, -.0735))
    scalar = MiniNativeScalar(owner, BasicScalarDeclaration("residual", -.125, digits=2))
    assert dict(scalar.named_modules())["levels.owner"] is owner
    assert not tuple(scalar.parameters())
    with torch.no_grad(), torch.device("meta"):
        result = scalar()
    assert tuple(result.shape) == ()
    assert result.dtype == torch.float32
    assert result.device.type == "cpu"
    assert result.item() == struct.unpack("<f", struct.pack("<f", math.tanh(-.125 + half(.0317) + half(-.0735))))[0]


def test_rms_gain_rejects_same_width_vector_from_other_path(pager):
    from omni_core.mini_native_gains import MiniNativeRMSNorm
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="other.scale_delta.owner", initial=(0., 0.))
    with pytest.raises(ValueError, match="declaration"):
        MiniNativeRMSNorm(owner, BasicRmsDeclaration("rms", 2))


def test_gain_qat_forward_matches_cold_values_and_revisions_publish_together(pager):
    from omni_core.mini_native_gains import MiniNativeRMSNorm, MiniNativeScalar
    from omni_core.mini_native_linear import mini_owner_learning
    from omni_core.mini_paged_vector import MiniPagedVector

    rms_owner = MiniPagedVector(pager, name="rms.scale_delta.owner", initial=(.0317, -.0735))
    scalar_owner = MiniPagedVector(pager, name="residual.levels.owner", initial=(.00982, -.01023))
    rms = MiniNativeRMSNorm(rms_owner, BasicRmsDeclaration("rms", 2, 0.5))
    scalar = MiniNativeScalar(scalar_owner, BasicScalarDeclaration("residual", -.125, digits=2))
    activity = torch.tensor([1., 2.])
    with torch.no_grad():
        initial_rms, initial_scalar = rms(activity), scalar()
    with mini_owner_learning(pager, ((rms_owner, 0), (scalar_owner, 0))) as (rms_update, scalar_update):
        training_rms, training_scalar = rms(activity), scalar()
        assert torch.equal(training_rms, initial_rms) and torch.equal(training_scalar, initial_scalar)
        (training_rms.sum() + training_scalar).backward()
        torch.testing.assert_close(rms_update.training_state.grad, torch.tensor([1., 2.]) / math.sqrt(3))
        torch.testing.assert_close(scalar_update.training_state.grad, torch.full((2,), 1 - initial_scalar.item() ** 2))
        with torch.no_grad():
            rms_update.training_state.add_(.12)
            scalar_update.training_state.sub_(.15)
        rms_update.publish()
        scalar_update.publish()
        assert (rms_owner.revision, scalar_owner.revision) == (0, 0)
    assert (rms_owner.revision, scalar_owner.revision) == (1, 1)
    pager.cool_to_budget(0)
    with torch.no_grad():
        assert not torch.equal(rms(activity), initial_rms)
        assert scalar().item() < initial_scalar.item()
    with scalar_owner.update(pager=pager, expected_revision=1) as update:
        # Unrounded master retained in the separate stream after publication.
        value = update.training_state[0].item()
        assert value == (torch.tensor(.00982) - .15).item()
        assert value != half(value)


def test_vector_bad_fp16_candidate_cannot_change_original_revision(pager):
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="role.owner", initial=(.5,))
    with pytest.raises(ValueError, match="fit finite FP16"):
        with owner.update(pager=pager, expected_revision=0) as update:
            with torch.no_grad():
                update.training_state.fill_(100000.)
            update.publish()
    assert owner.revision == 0
    with owner.inference(pager=pager) as source:
        assert source.values == (.5,)


@pytest.fixture
def vector_pagers(pager, tmp_path):
    pagers = []

    def create():
        core = NativeCorePager(tmp_path / f"restore-{len(pagers)}", cpu_hot_bytes=0,
                               resource_policy=pager.shared_resource_policy, chunk_bytes=8)
        pagers.append(core)
        return core

    yield create
    for core in reversed(pagers):
        core.close()


def test_vector_checkpoint_restores_updated_cold_halves_and_exact_masters(pager, vector_pagers, tmp_path, monkeypatch):
    from omni_core.bounded_tensor_io import BoundedTensorFile
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="role.owner", initial=(.0317, -.0735, -0.))
    with owner.update(pager=pager, expected_revision=0) as update:
        with torch.no_grad():
            update.training_state[:2].add_(.12)
        expected_master = update.training_state.detach().clone()
        update.publish()
    pager.cool_to_budget(0)
    path = tmp_path / "vector.safetensors"
    owner.save(path, pager=pager)
    reader = BoundedTensorFile(path)
    assert set(reader.specs) == {"_mini_fp16_values", "_mini_fp32_masters"}
    assert reader.metadata["revision"] == "1"
    pager.retire(owner)
    cold = vector_pagers()
    # A checkpoint must not run initialized birth or synthesize a fallback.
    monkeypatch.setattr(MiniPagedVector, "__init__", lambda *a, **k: pytest.fail("dense/initialized fallback"))
    restored = MiniPagedVector.reopen(path, pager=cold, name="role.owner", length=3)
    assert restored.revision == 1
    assert not tuple(restored.parameters())
    assert cold.status()["cpuHeapBytes"] == 0
    assert cold.status()["cpuMappedLogicalBytes"] == 18
    with restored.inference(pager=cold) as snapshot:
        assert snapshot.values == tuple(half(value) for value in expected_master.tolist())
        assert math.copysign(1, snapshot.values[-1]) == -1
    with restored.update(pager=cold, expected_revision=1) as update:
        assert torch.equal(update.training_state, expected_master)
        with torch.no_grad():
            update.training_state.add_(.01)
        update.publish()
    assert restored.revision == 2
    with pytest.raises(RuntimeError, match="stale"):
        with restored.update(pager=cold, expected_revision=1):
            pytest.fail("stale checkpoint revision accepted")


def test_vector_bound_reopen_reuses_outer_checkpoint_scope(pager, vector_pagers, tmp_path):
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="source.owner", initial=(1.0002,))
    path = tmp_path / "vector.safetensors"
    owner.save(path, pager=pager)
    cold = vector_pagers()
    with pytest.raises(ValueError, match="scope"):
        MiniPagedVector._reopen_bound(path, pager=cold, name="outside.owner", length=1)
    with cold.construction(from_checkpoint=True):
        first = MiniPagedVector._reopen_bound(path, pager=cold, name="first.owner", length=1)
        second = MiniPagedVector._reopen_bound(path, pager=cold, name="second.owner", length=1)
        with pytest.raises(ValueError, match="scope"):
            MiniPagedVector.reopen(path, pager=cold, name="nested.owner", length=1)
    assert cold.status()["registeredPackedOwners"] == 2
    assert first.revision == second.revision == 0
    with first.inference(pager=cold) as snapshot:
        assert snapshot.values == (1.,)


@pytest.mark.parametrize("stream", ["_mini_fp16_values", "_mini_fp32_masters"])
def test_vector_checkpoint_rejects_corrupted_stream_without_partial_owner(pager, vector_pagers, tmp_path, stream):
    from omni_core.bounded_tensor_io import BoundedTensorFile
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="source.owner", initial=(1.0002, -.5))
    path = tmp_path / "vector.safetensors"
    owner.save(path, pager=pager)
    offset = BoundedTensorFile(path).specs[stream].offset
    with path.open("r+b") as target:
        target.seek(offset)
        first = target.read(1)
        target.seek(offset)
        target.write(bytes([first[0] ^ 1]))
    cold = vector_pagers()
    with pytest.raises(ValueError, match="integrity"):
        MiniPagedVector.reopen(path, pager=cold, name="role.owner", length=2)
    assert cold.status()["registeredPackedOwners"] == 0


def test_vector_checkpoint_rejects_valid_hashes_for_inconsistent_pair(pager, vector_pagers, tmp_path):
    from hashlib import sha256
    from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="source.owner", initial=(1.,))
    path = tmp_path / "vector.safetensors"
    owner.save(path, pager=pager)
    metadata = dict(BoundedTensorFile(path).metadata)
    raw = {"_mini_fp16_values": struct.pack("<e", 2.), "_mini_fp32_masters": struct.pack("<f", 1.)}
    metadata.update({key: sha256(value).hexdigest() for key, value in raw.items()})
    atomic_save_tensors_bounded(path, {key: torch.tensor(list(value), dtype=torch.uint8)
                                     for key, value in raw.items()}, metadata=metadata, chunk_bytes=8)
    cold = vector_pagers()
    with pytest.raises(ValueError, match="match.*FP32"):
        MiniPagedVector.reopen(path, pager=cold, name="role.owner", length=1)
    assert cold.status()["registeredPackedOwners"] == 0


def test_vector_checkpoint_validates_bound_length_and_header_before_allocation(pager, vector_pagers, tmp_path, monkeypatch):
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="source.owner", initial=(1.,))
    path = tmp_path / "vector.safetensors"
    owner.save(path, pager=pager)
    cold = vector_pagers()
    monkeypatch.setattr(cold, "allocate", lambda *a, **k: pytest.fail("allocation before header validation"))
    for length in (0, True, 1.0, 2):
        with pytest.raises(ValueError):
            MiniPagedVector.reopen(path, pager=cold, name="role.owner", length=length)
    with path.open("r+b") as target:
        target.write(struct.pack("<Q", 4097))
    with pytest.raises(ValueError, match="header"):
        MiniPagedVector.reopen(path, pager=cold, name="role.owner", length=1)
    assert cold.status()["registeredPackedOwners"] == 0


def test_vector_restore_allocator_never_publishes_unloaded_bytes(pager, vector_pagers, monkeypatch):
    from omni_core.mini_paged_vector import MiniPagedVector

    cold = vector_pagers()
    monkeypatch.setattr(MiniPagedVector, "__init__", lambda *a, **k: pytest.fail("initialized fallback"))
    with cold.construction():
        with pytest.raises(ValueError, match="checkpoint scope"):
            MiniPagedVector._allocate_for_restore(cold, name="role.owner", length=2)
    assert cold.status()["registeredPackedOwners"] == 0
    with pytest.raises(InterruptedError, match="cancel restore"):
        with cold.construction(from_checkpoint=True):
            restored = MiniPagedVector._allocate_for_restore(cold, name="role.owner", length=2)
            assert restored._publication is None
            assert not cold._owners[restored].loaded
            assert cold.status()["cpuHeapBytes"] == 0
            with pytest.raises(RuntimeError, match="publication"):
                with restored.inference(pager=cold):
                    pytest.fail("unloaded bytes became inference")
            raise InterruptedError("cancel restore")
    assert cold.status()["registeredPackedOwners"] == 0


@pytest.mark.parametrize("revision", ["-1", "01", "9223372036854775808", "1.0"])
def test_vector_checkpoint_rejects_invalid_revision_before_pages(pager, vector_pagers, tmp_path, monkeypatch, revision):
    from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded
    from omni_core.mini_paged_vector import MiniPagedVector

    owner = MiniPagedVector(pager, name="source.owner", initial=(1.,))
    path = tmp_path / "vector.safetensors"
    owner.save(path, pager=pager)
    metadata = dict(BoundedTensorFile(path).metadata)
    metadata["revision"] = revision
    atomic_save_tensors_bounded(path, dict(owner.named_buffers()), metadata=metadata, chunk_bytes=8)
    cold = vector_pagers()
    monkeypatch.setattr(cold, "allocate", lambda *a, **k: pytest.fail("allocation before metadata validation"))
    with pytest.raises(ValueError, match="metadata"):
        MiniPagedVector.reopen(path, pager=cold, name="role.owner", length=1)
    assert cold.status()["registeredPackedOwners"] == 0


def test_vector_component_save_and_load_use_bounded_io_and_real_spill_lease(pager, vector_pagers, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from omni_core import mini_paged_vector as vectors
    from omni_core.bounded_tensor_io import BoundedTensorFile

    owner = vectors.MiniPagedVector(pager, name="source.owner", initial=(1.0002,) * 9)
    path = tmp_path / "vector.safetensors"
    saved, chunks, ram_admissions = [], [], []
    original_writer = vectors.atomic_save_tensors_bounded
    original_copy = BoundedTensorFile.copy_into
    original_ram = pager.shared_resource_policy.reserve_ram

    @contextmanager
    def admitted(size, reason, *args, **kwargs):
        ram_admissions.append((size, reason))
        with original_ram(size, reason, *args, **kwargs) as lease:
            yield lease

    def writer(target, values, **kwargs):
        assert kwargs["chunk_bytes"] == 8
        assert kwargs["spill_lease"] is not None
        saved.append(target)
        return original_writer(target, values, **kwargs)

    def copy(reader, key, target, **kwargs):
        on_chunk = kwargs.get("on_chunk")

        def observe(name, offset, size):
            chunks.append(size)
            if on_chunk is not None:
                on_chunk(name, offset, size)

        kwargs["on_chunk"] = observe
        return original_copy(reader, key, target, **kwargs)

    monkeypatch.setattr(pager.shared_resource_policy, "reserve_ram", admitted)
    monkeypatch.setattr(vectors, "atomic_save_tensors_bounded", writer)
    monkeypatch.setattr(BoundedTensorFile, "copy_into", copy)
    owner.save(path, pager=pager)
    restored = vectors.MiniPagedVector.reopen(path, pager=vector_pagers(), name="role.owner", length=9)
    assert saved == [path]
    assert chunks and max(chunks) <= 8
    assert restored.revision == 0
    assert any("vector save admission" in reason for _, reason in ram_admissions)
    assert any("vector load admission" in reason for _, reason in ram_admissions)
