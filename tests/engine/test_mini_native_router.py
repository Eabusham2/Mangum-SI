from pathlib import Path

import pytest
import torch

from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture
def weights(tmp_path: Path):
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-router-fixture",
        shared_storage_pool_bytes=8 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        execution_device="cpu")
    pager = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    try:
        yield pager
    finally:
        pager.close()


def build(weights, neurons=65):
    from omni_core.mini_native_router import construct_mini_router

    config = OmniConfig.micro()
    config.router_neurons = neurons
    return construct_mini_router(build_basic_brain_plan(config), weights)


def test_route_uses_published_projections_and_real_persistent_lif(weights):
    from omni_core.mini_native_router import mini_router_owners
    from omni_core.mini_native_linear import MiniNativeLinear
    from omni_core.spiking import LIFPopulation

    router = build(weights)
    assert type(router.population) is LIFPopulation
    assert type(router.input_projection) is type(router.output_projection) is MiniNativeLinear
    assert not tuple(router.parameters())
    assert set(mini_router_owners(router)) == set(weights._owners)
    idea = torch.zeros((1, 32))
    # Zero idea gives exactly 0.5 drive and zero recurrence. The two ticks
    # have membrane 0.5, then 0.94 - 0.55 = 0.39 with one hard spike.
    with torch.no_grad():
        result, metrics = router.route(idea, steps=2, learn=False)
        expected = .25 * router.output_projection(torch.full((1, 65), .5)).tanh()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(router.population.membrane, torch.full((65,), .39))
    torch.testing.assert_close(router.population.spike_count, torch.ones(65))
    assert metrics["spikes"] == 65 and metrics["spike_rate"] == 1.
    assert metrics["stdp_update"] == metrics["active_synapses"] == 0.
    assert not bool(router.synapses.pre_trace.any())
    assert not bool(router.synapses.post_trace.any())


def test_append_native_population_preserves_old_owners_history_and_outward_bytes(weights):
    from omni_core import mini_native_router as native

    append = getattr(native, "append_mini_router_population", None)
    assert callable(append), "Mini has no native append-only packed population"
    router = build(weights, neurons=5)
    # Populate nontrivial original temporal history and a known sparse owner.
    router.synapses.allocate_block("r0_c0")
    cue = torch.linspace(-.25, .25, 32).reshape(1, 32)
    with torch.no_grad():
        router.route(cue, steps=3, learn=False)
        history = {name: (value, value.clone()) for name, value in router.named_buffers()}
        old = {owner: owner._publication for owner in native.mini_router_owners(router)}
        expected, _ = router.route(cue, steps=3, learn=False)
        next_history = {name: value.clone() for name, value in router.named_buffers()}
        for value, saved in history.values():
            value.copy_(saved)
        selected = append(router, 3)
        assert selected["neurons"] == 3 and len(selected["planSha256"]) == 64
        assert router.neurons == 5 and router.total_neurons == 8
        assert {owner._name for owner in native.mini_router_owners(router) if owner not in old} == {
            "router.growth.0.input_projection", "router.growth.0.output_projection"}
        assert all(owner._publication == seal for owner, seal in old.items())
        for name, (value, saved) in history.items():
            assert router.get_buffer(name) is value and torch.equal(value, saved)
        actual, _ = router.route(cue, steps=3, learn=False)
        assert actual.numpy().tobytes() == expected.numpy().tobytes()
        assert all(torch.equal(router.get_buffer(name), saved) for name, saved in next_history.items())
        assert router.growth[0].population.spike_count.numel() == 3
    router.close()


def test_selected_population_restores_actual_packed_archive_before_use(weights, tmp_path):
    from omni_core import mini_native_router as native
    from omni_core.mini_checkpoint_context import _mini_checkpoint_scope
    from omni_core.mini_decoder_checkpoint import (
        _CHECKPOINT_KEY, _ModuleCheckpointSource, _checkpoint_reader, _save_module_checkpoint,
    )
    from omni_core.mini_router_growth import (
        checkpoint_mini_router_populations, checked_mini_connected_router_growth, router_growth_root_record,
    )

    config = OmniConfig.micro()
    config.router_neurons = 5
    plan = build_basic_brain_plan(config)
    router = native.construct_mini_router(plan, weights)
    issued = native.append_mini_router_population(router, 3)
    router.growth[0].synapses.allocate_block("r0_c0")
    parents = ("1" * 64, "2" * 64)
    selection = router_growth_root_record(parents, ((issued,), ()))
    rows = checked_mini_connected_router_growth(selection, parent_roots=parents)[0]
    with pytest.raises(ValueError, match="foreign regional"):
        checked_mini_connected_router_growth(selection, parent_roots=parents[::-1])
    with torch.no_grad():
        router.growth[0].synapses.pre_trace.fill_(1.25)
        router.route(torch.zeros(32), steps=2, learn=False)
        history = {name: value.clone() for name, value in router.named_buffers()}
        owners = tuple((owner._name, owner._publication) for owner in native.mini_router_owners(router))
        path = tmp_path / "router.safetensors"
        image = torch.nn.Module()
        image.add_module("router", router)
        _save_module_checkpoint(image, native.mini_router_owners(router), weights, path,
                                format_name="mini-router-cold-test", plan_hash=plan.record_sha256)
        expected, _ = router.route(torch.zeros(32), steps=2, learn=False)
    router.close()

    restored_pager = NativeCorePager(tmp_path / "restored", cpu_hot_bytes=weights.cpu_hot_bytes, accelerator_hot_bytes=0,
        resource_policy=weights.shared_resource_policy, reserve_disk=weights.shared_resource_policy.require_disk)
    try:
        with _checkpoint_reader(plan, restored_pager, path, sparse=True) as reader:
            source = _ModuleCheckpointSource(_CHECKPOINT_KEY, plan, restored_pager, reader, format_name="mini-router-cold-test")
            with pytest.raises(ValueError, match="unselected or incomplete"):
                checkpoint_mini_router_populations(source, tensor_root="")
            with pytest.raises(ValueError, match="changed its selected packed"):
                checkpoint_mini_router_populations(source, ({**rows[0], "neurons": 4},), tensor_root="")
            control = "router.growth.0.population.membrane"
            original = source.controls.pop(control)
            with pytest.raises(ValueError, match="temporal activity"):
                checkpoint_mini_router_populations(source, rows, tensor_root="")
            source.controls[control] = original
            selected = checkpoint_mini_router_populations(source, rows, tensor_root="")
            from types import SimpleNamespace

            source.reader = SimpleNamespace(specs=reader.specs, tensor=lambda name: torch.tensor(4) if name.endswith(".region_ends") else reader.tensor(name))
            with pytest.raises(ValueError, match="actual appended population frontier"):
                checkpoint_mini_router_populations(source, rows, tensor_root="")
            source.reader = reader
            with restored_pager._lock, _mini_checkpoint_scope(restored_pager):
                restored = native.construct_mini_router(plan, restored_pager)
                [(population, sites)] = selected
                native.append_mini_router_population(restored, 3, _selected=population)
                for key in sites:
                    restored.growth[0].synapses.allocate_block(key)
                image = torch.nn.Module()
                image.add_module("router", restored)
                with restored_pager.construction(from_checkpoint=True):
                    source.install(image, native.mini_router_owners(restored))
        assert tuple((owner._name, owner._publication) for owner in native.mini_router_owners(restored)) == owners
        for name, value in restored.named_buffers():
            assert torch.equal(value, history[name]), name
        with torch.no_grad():
            value, _ = restored.route(torch.zeros(32), steps=2, learn=False)
            assert value.numpy().tobytes() == expected.numpy().tobytes()
        restored.close()
    finally:
        restored_pager.close()


def test_connected_causal_tick_has_original_prefix_and_real_appended_readout(weights):
    from omni_core.mini_connected_decoder import _MiniConnectedRegion
    from omni_core.mini_native_linear import mini_linear_learning
    from omni_core.mini_native_router import append_mini_router_population

    region = _MiniConnectedRegion.__new__(_MiniConnectedRegion)
    torch.nn.Module.__init__(region)
    region.router = build(weights, 5)
    cue = torch.linspace(-.25, .25, 32).reshape(1, 32)
    controls = {"threshold_offset": torch.tensor([.01])}
    with torch.no_grad():
        before = region._initial_router_membrane(cue)
        value, original_membrane, previous = region._condition_router(cue, controls, before, torch.zeros_like(before))
        append_mini_router_population(region.router, 3)
        expanded = region._initial_router_membrane(cue)
        born, next_membrane, next_spikes = region._condition_router(cue, controls, expanded, torch.zeros_like(expanded))
        assert expanded.shape == (1, 8) and next_spikes.shape == (1, 8)
        assert torch.equal(next_membrane[:, :5], original_membrane) and torch.equal(next_spikes[:, :5], previous)
        assert born.numpy().tobytes() == value.numpy().tobytes()
        assert torch.equal(region.router.population.membrane, torch.zeros(5))  # Inference remains private.
    output = region.router.growth[0].output_projection
    with mini_linear_learning(((output, 0),)) as (learned,):
        with torch.no_grad():
            learned.training_state.bias.fill_(.25)
        learned.publish()
    with torch.no_grad():
        learned, _, _ = region._condition_router(cue, controls, expanded, torch.zeros_like(expanded))
        torch.testing.assert_close(learned, value + .25 * torch.tensor(.25).tanh(), rtol=0, atol=0)
    region.router.close()


def test_evolution_router_selects_only_one_original_region_and_preserves_its_prior_frontier():
    from omni_core import mini_router_growth as growth

    select = getattr(growth, "advance_mini_connected_router_growth", None)
    assert callable(select), "no cold append frontier planner"
    first, second = OmniConfig.micro(), OmniConfig.micro()
    first.router_neurons, second.router_neurons = 7, 5
    plans = build_basic_brain_plan(first), build_basic_brain_plan(second)
    roots = "a" * 64, "b" * 64
    born, region = select(None, roots, plans, 2)
    assert region == 1 and born["regions"][0]["populations"] == []
    later, region = select(born, roots, plans, 3)
    assert region == 0 and later["regions"][1] == born["regions"][1]
    assert later["regions"][0]["populations"] == [growth.declare_mini_router_population(plans[0], 0, 3).wire()]
    forged = {**born, "regions": [born["regions"][0], {**born["regions"][1], "populations": [{"neurons": 2, "planSha256": "f" * 64}]}]}
    with pytest.raises(ValueError, match="original packed population plan"):
        select(forged, roots, plans, 3)


def test_cold_evolution_checks_real_new_packed_master_and_original_controls(weights, tmp_path):
    from hashlib import sha256
    from omni_core.mini_connected_nap_candidate import _owner_streams, _verify_streams
    from omni_core.mini_decoder_checkpoint import _controls, _digest, _owner_prefixes, _save_module_checkpoint
    from omni_core.mini_native_linear import mini_linear_learning
    from omni_core.mini_native_router import (
        append_mini_router_population, construct_mini_router, mini_router_owners, train_mini_router_population_residual,
    )

    config = OmniConfig.micro()
    config.router_neurons = 5
    plan = build_basic_brain_plan(config)
    router = construct_mini_router(plan, weights)
    image, forest = torch.nn.Module(), torch.nn.Module()
    image.add_module("forest", forest)
    forest.add_module("router", router)
    original = {name: _digest(value) for name, value in _controls(image.state_dict(keep_vars=True),
        _owner_prefixes(image, mini_router_owners(router))).items()}
    selected = append_mini_router_population(router, 3)
    tail = router.growth[0]

    def verify(filename):
        path = tmp_path / filename
        owners = mini_router_owners(router)
        _save_module_checkpoint(image, owners, weights, path, format_name="mini-router-cold-test", plan_hash=plan.record_sha256)
        receipt = {"path": filename, "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}
        return _verify_streams(tmp_path, receipt, _owner_streams((("", image),), owners), weights.shared_resource_policy,
            None, format_name="mini-router-cold-test", plan=plan.record_sha256, original_controls=original, router_role=(plan, (selected,)))

    with pytest.raises(ValueError, match="did not learn outward native packed"):
        verify("birth.safetensors")
    views = tail.input_projection, tail.output_projection
    with mini_linear_learning(((views[1], 0),)) as (outgoing,):
        with torch.no_grad():
            outgoing.training_state.primary.u.fill_(-1.)
        outgoing.publish()
    with pytest.raises(ValueError, match="did not learn outward native packed"):
        verify("different-packed-signs-with-zero-gain.safetensors")
    with mini_linear_learning(tuple((view, view.owner.revision) for view in views)) as (_, outgoing):
        residual = train_mini_router_population_residual(router, tail, torch.ones((1, 32)))
        assert torch.equal(residual, torch.zeros_like(residual))
        residual.sum().backward()
        with torch.no_grad():
            master = outgoing.training_state.bias
            assert bool(torch.count_nonzero(master.grad))
            master.add_(master.grad, alpha=.1)
        outgoing.publish()
    assert verify("trained.safetensors")["router.growth.0.output_projection"][0] == 2
    with torch.no_grad():
        router.population.membrane.fill_(.125)
    with pytest.raises(ValueError, match="preserve every original temporal byte"):
        verify("modified.safetensors")
    router.close()


def test_sparse_factor_tiles_read_correct_orientation_and_mask_population_edge(weights):
    from omni_core.mini_native_linear import mini_linear_learning
    from omni_core.mini_native_router import mini_router_owners

    router = build(weights)
    block = router.synapses.allocate_block("r1_c0")
    assert len(mini_router_owners(router)) == 3
    assert block.owner.layout.rows == block.owner.layout.cols == 64
    with torch.no_grad():
        assert not bool(router.synapses(torch.ones(65)).any())
    with mini_linear_learning(((block, 0),)) as (update,):
        state = update.training_state
        with torch.no_grad():
            for path in (state.primary, state.residual):
                if path is not None:
                    path.u.fill_(1.)
                    path.v.fill_(1.)
                    path.h.fill_(1.)
                    path.g.fill_(1.)
                    path.l.zero_()
            state.primary.l[0] = .5
        update.publish()
    with torch.no_grad():
        activity = router.synapses(torch.ones(65))
        torch.testing.assert_close(activity[:64], torch.zeros(64))
        assert activity[64] == 32.
        weights.evict(block.owner)
        torch.testing.assert_close(router.synapses(torch.ones(65)), activity, rtol=0, atol=0)
        router.population.reset()
        _, metrics = router.route(torch.zeros(32), steps=3, learn=False)
    assert metrics["active_synapses"] == 64.
    assert router.population.membrane[64] > router.population.membrane[0]


def test_learning_publishes_real_factor_tiles_and_next_tick_uses_them(weights):
    from omni_core.mini_native_router import mini_router_owners

    router = build(weights, 1)
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(100.)
        output, metrics = router.route(torch.zeros(32), steps=2, learn=True)
        # First tick has old pre=100, post=1: a strong causal update. It
        # cannot affect that tick's .302 membrane, but drives the next tick.
        assert router.population.membrane.item() > 1.
        assert metrics["stdp_update"] > 3.
        assert metrics["spikes"] == 2.
        assert torch.isfinite(output).all()
        assert len(mini_router_owners(router)) == 3
        owner = router.synapses.blocks["r0_c0"].owner
        assert owner.revision == 1
        assert all(item.revision == 0 for item in mini_router_owners(router)[:2])
        assert router.synapses(torch.ones(1)).item() > 1.
        weights.evict(owner)
        assert router.synapses(torch.ones(1)).item() > 1.
        decay = 0.8824969025845955
        torch.testing.assert_close(router.synapses.pre_trace, torch.tensor([100 * decay**2 + 1]))
        torch.testing.assert_close(router.synapses.post_trace, torch.tensor([decay + 1]))
        assert router.synapses.plasticity_events.item() == 2
    with pytest.raises(RuntimeError, match="no_grad"):
        router.route(torch.zeros(32), learn=True)


def test_learning_keeps_dormant_edge_contacts_exact_zero(weights):
    from omni_core.mini_littlebit_ops import PackedMiniProjection

    router = build(weights, 3)
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(1.)
        _, metrics = router.route(torch.zeros(32), steps=1, learn=True)
        assert metrics["stdp_update"] == pytest.approx(9 * .035)
        assert metrics["active_synapses"] == 9
        block = router.synapses.blocks["r0_c0"]
        with block.owner.inference(pager=weights) as source:
            assert type(source.projection) is PackedMiniProjection
            rows = torch.tensor(source.projection.gather(tuple(range(64))))
        assert bool(rows[:3, :3].gt(0).all())
        assert not bool(rows[3:].any())
        assert not bool(rows[:, 3:].any())


def test_failed_learning_retires_birth_and_restores_activity_and_rng(weights, monkeypatch):
    import omni_core.mini_paged_owner as storage

    router = build(weights, 3)
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(1.)
    before = {name: value.clone() for name, value in router.named_buffers()}
    original_owners = tuple(weights._owners)
    rng = torch.get_rng_state().clone()
    original_copy = storage.MiniPagedProjection._copy_stream
    failed = False

    def fail_after_real_copy(owner, name, target, value):
        nonlocal failed
        original_copy(owner, name, target, value)
        # Birth copies are revision-zero streams. Fail after a publication
        # has really changed packed bytes, not while constructing the tile.
        if (not failed and name == "_mini_packed_weights" and owner in weights._owners
                and owner._publication is not None and "synapses.blocks" in owner._name):
            failed = True
            raise OSError("injected Mini tile publication failure")

    monkeypatch.setattr(storage.MiniPagedProjection, "_copy_stream", fail_after_real_copy)
    with torch.no_grad(), pytest.raises(OSError, match="injected"):
        router.route(torch.zeros(32), steps=1, learn=True)
    assert tuple(weights._owners) == original_owners
    assert not router.synapses.blocks
    assert torch.equal(torch.get_rng_state(), rng)
    for name, value in router.named_buffers():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_silent_learning_advances_traces_without_allocating_contact_storage(weights):
    router = build(weights, 3)
    with torch.no_grad():
        _, metrics = router.route(torch.zeros(32), steps=1, learn=True)
    assert not router.synapses.blocks
    assert metrics["stdp_update"] == 0.
    torch.testing.assert_close(router.population.membrane, torch.full((3,), .5))


def test_failed_multitile_publication_restores_existing_bytes_and_removes_new_tiles(weights, monkeypatch):
    import omni_core.mini_paged_owner as storage
    from omni_core.mini_native_router import mini_router_owners

    router = build(weights, 65)
    existing = router.synapses.allocate_block("r0_c0").owner
    with torch.no_grad(), existing.inference(pager=weights) as source:
        before_payload = source.projection.payload
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(1.)
    before = {name: value.clone() for name, value in router.named_buffers()}
    revisions = tuple(owner.revision for owner in mini_router_owners(router))
    epochs = weights._revision, weights._learning_revision
    original = storage.MiniPagedProjection._copy_stream
    copies = 0

    def fail_second_owner_after_copy(owner, name, target, value):
        nonlocal copies
        original(owner, name, target, value)
        if owner._publication is not None and name == "_mini_packed_weights" and "synapses.blocks" in owner._name:
            copies += 1
            if copies == 2:
                raise OSError("second owner publication failure")

    monkeypatch.setattr(storage.MiniPagedProjection, "_copy_stream", fail_second_owner_after_copy)
    with torch.no_grad(), pytest.raises(OSError, match="second owner"):
        router.route(torch.zeros(32), steps=1, learn=True)
    assert tuple(router.synapses.blocks) == ("r0_c0",)
    assert tuple(owner.revision for owner in mini_router_owners(router)) == revisions
    assert (weights._revision, weights._learning_revision) == epochs
    for name, value in router.named_buffers():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    with torch.no_grad(), existing.inference(pager=weights) as source:
        assert source.projection.payload == before_payload
    # Retry publishes all four real sparse factor tiles, including the
    # one-neuron edge. A failed provisional birth must not poison the names.
    with torch.no_grad():
        _, metrics = router.route(torch.zeros(32), steps=1, learn=True)
    assert len(router.synapses.blocks) == 4
    assert metrics["active_synapses"] == 65 * 65


def test_projection_resource_denial_rolls_back_provisional_birth(weights, monkeypatch):
    router = build(weights, 3)
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(1.)
    before = {name: value.clone() for name, value in router.named_buffers()}
    original = weights.shared_resource_policy.reserve_ram

    def deny_projection(amount, purpose, *args, **kwargs):
        if purpose == "Mini STDP bounded factor projection":
            raise MemoryError("bounded factor projection denied")
        return original(amount, purpose, *args, **kwargs)

    monkeypatch.setattr(weights.shared_resource_policy, "reserve_ram", deny_projection)
    with torch.no_grad(), pytest.raises(MemoryError, match="denied"):
        router.route(torch.zeros(32), steps=1, learn=True)
    assert len(weights._owners) == 2
    assert not router.synapses.blocks
    for name, value in router.named_buffers():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_anti_causal_learning_depresses_real_factor_weight(weights):
    router = build(weights, 3)
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.post_trace.fill_(1.)
        # First tick supplies post spikes; second tick has pre spikes with
        # no old presynaptic trace, producing only anti-causal timing.
        router.route(torch.zeros(32), steps=2, learn=True)
        recurrent = router.synapses(torch.ones(3))
    assert bool(recurrent.lt(0).all())


def test_next_tick_reads_exact_frozen_bytes_not_unrounded_factor_masters(weights, monkeypatch):
    import omni_core.mini_router_learning as learning
    from omni_core.mini_littlebit_ops import PackedMiniProjection
    from omni_core.spiking import LIFPopulation

    router = build(weights, 3)
    original_projection, original_step = learning._project_timing, LIFPopulation.step
    candidates, currents = [], []

    def capture_projection(*args):
        result = original_projection(*args)
        candidates.append(result)
        return result

    def capture_current(population, current, **kwargs):
        currents.append(current.clone())
        return original_step(population, current, **kwargs)

    monkeypatch.setattr(learning, "_project_timing", capture_projection)
    monkeypatch.setattr(LIFPopulation, "step", capture_current)
    with torch.no_grad():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(1.)
        router.route(torch.zeros(32), steps=2, learn=True)
    first = PackedMiniProjection(candidates[0].layout, candidates[0].packed_weights)
    physical = torch.tensor(first.forward([1., 1., 1.] + [0.] * 61)[:3])
    torch.testing.assert_close(currents[1], .5 + .35 * physical, rtol=0, atol=0)


def test_inference_mode_learning_preserves_real_factor_state_and_no_grad_contract(weights):
    router = build(weights, 3)
    with torch.inference_mode():
        router.population.membrane.fill_(.4)
        router.synapses.pre_trace.fill_(1.)
        _, metrics = router.route(torch.zeros(32), steps=1, learn=True)
    assert metrics["active_synapses"] == 9


def test_trace_math_has_real_per_neuron_decay_without_dense_pair_tensor(weights):
    router = build(weights, 3)
    with torch.no_grad():
        router.synapses.pre_trace.copy_(torch.tensor([1., 2., 3.]))
        router.synapses.post_trace.copy_(torch.tensor([3., 2., 1.]))
        router.synapses._advance_traces(torch.tensor([1., 0., 0.]), torch.tensor([0., 1., 0.]))
    decay = 0.8824969025845955  # exp(-1 / 8), independent expected policy.
    torch.testing.assert_close(router.synapses.pre_trace, torch.tensor([decay + 1., 2 * decay, 3 * decay]))
    torch.testing.assert_close(router.synapses.post_trace, torch.tensor([3 * decay, 2 * decay + 1., decay]))
    assert not router.synapses.blocks


def test_binding_refuses_replaced_activity_leaf_and_duplicate_or_outside_tile(weights):
    from omni_core.mini_native_router import mini_router_owners

    router = build(weights)
    with pytest.raises(ValueError, match="existing owner"):
        build(weights)
    with pytest.raises(ValueError, match="population"):
        router.synapses.allocate_block("r2_c0")
    router.population.membrane = router.population.membrane.clone()
    with pytest.raises(RuntimeError, match="owned"):
        mini_router_owners(router)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_idea_refuses_before_lif_mutation(weights, value):
    router = build(weights, 3)
    with torch.no_grad(), pytest.raises(ValueError, match="finite"):
        router.route(torch.full((32,), value), learn=False)
    assert not bool(router.population.membrane.any())


def test_projection_replacement_or_geometry_tampering_cannot_drive_owned_lif(weights):
    from omni_core.mini_native_router import mini_router_owners

    router = build(weights, 3)
    router.input_projection.in_features = 31
    with pytest.raises(RuntimeError, match="owned"):
        mini_router_owners(router)


def test_noisy_population_hooks_cannot_change_route_policy(weights):
    router = build(weights, 3)
    handle = router.population.register_forward_pre_hook(lambda *args: None)
    try:
        with torch.no_grad(), pytest.raises(RuntimeError, match="hooks"):
            router.route(torch.zeros(32), learn=False)
    finally:
        handle.remove()
