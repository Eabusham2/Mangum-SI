from pathlib import Path

import pytest
import torch

from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.liquid import CfCCell, LTCCell, LiquidController
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture
def weights(tmp_path: Path):
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-liquid-fixture",
        shared_storage_pool_bytes=8 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        execution_device="cpu")
    pager = NativeCorePager(tmp_path / "weights", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    try:
        yield pager
    finally:
        pager.close()


def build(weights, mode):
    from omni_core.mini_native_liquid import construct_mini_liquid

    config = OmniConfig.micro()
    config.liquid_mode = mode
    config.liquid_steps = 4
    plan = build_basic_brain_plan(config)
    return construct_mini_liquid(plan, weights)


@pytest.mark.parametrize("mode,cell,count", [("cfc", CfCCell, 4), ("ltc", LTCCell, 6)])
def test_actual_controller_retains_ordinary_math_and_only_mini_owners(weights, mode, cell, count):
    from omni_core.mini_native_liquid import mini_liquid_owners
    from omni_core.mini_native_linear import MiniNativeLinear

    controller = build(weights, mode)
    assert type(controller) is LiquidController
    assert type(controller.cell) is cell
    assert not tuple(controller.parameters())
    owners = mini_liquid_owners(controller)
    assert len(owners) == count
    assert set(owners) == set(weights._owners)
    assert all(type(module) is MiniNativeLinear for module in controller.modules() if hasattr(module, "owner"))
    inputs = torch.linspace(-.3, .3, 64).reshape(2, 32)
    state = torch.full((2, 32), .2)
    with torch.no_grad():
        hidden, controls = controller(inputs, state=state, elapsed=.7)
        zero_elapsed, _ = controller(inputs, state=state, elapsed=0.)
    assert hidden.shape == (2, 32) and bool(hidden.isfinite().all())
    assert not torch.equal(hidden, state)
    if mode == "cfc":
        torch.testing.assert_close(zero_elapsed, state, rtol=0, atol=0)
    else:
        torch.testing.assert_close(zero_elapsed, state.tanh().tanh().tanh().tanh())
        with torch.no_grad():
            # Fixed Basic initializer is preserved through Mini's own FP16
            # factor birth, whose measured representation error is < 1e-4.
            torch.testing.assert_close(controller.cell.leak_logit(torch.ones((1, 1))),
                                       torch.full((1, 32), -.25), rtol=0, atol=1e-4)
            torch.testing.assert_close(controller.cell.capacitance_logit(torch.ones((1, 1))), torch.zeros((1, 32)))
    assert set(controls) == {"retention", "threshold_offset", "noise_scale", "ponder_scale"}
    assert all(value.shape == (2,) for value in controls.values())
    assert bool(((controls["retention"] >= 0) & (controls["retention"] <= 1)).all())
    assert bool(((controls["threshold_offset"] >= -.15) & (controls["threshold_offset"] <= .15)).all())
    assert bool(((controls["noise_scale"] >= .25) & (controls["noise_scale"] <= 1.75)).all())
    assert bool(((controls["ponder_scale"] >= .5) & (controls["ponder_scale"] <= 3.)).all())


@pytest.mark.parametrize("mode", ["cfc", "ltc"])
def test_real_recurrent_loss_has_input_state_and_owner_gradients_and_publishes(weights, mode):
    from omni_core.mini_native_liquid import mini_liquid_owners
    from omni_core.mini_native_linear import mini_owner_learning

    controller = build(weights, mode)
    owners = mini_liquid_owners(controller)
    inputs = torch.linspace(-.2, .2, 64).reshape(2, 32).requires_grad_()
    state = torch.full((2, 32), .1, requires_grad=True)
    with torch.no_grad():
        original_hidden, original_controls = controller(inputs.detach(), state=state.detach(), elapsed=.4)
    with pytest.raises(RuntimeError, match="learning scope"):
        controller(inputs, state=state)
    with mini_owner_learning(weights, tuple((owner, 0) for owner in owners)) as updates:
        hidden, controls = controller(inputs, state=state, elapsed=.4)
        loss = hidden.square().sum() + sum(value.square().sum() for value in controls.values())
        loss.backward()
        assert inputs.grad is not None and bool(inputs.grad.ne(0).any())
        assert state.grad is not None and bool(state.grad.ne(0).any())
        for update in updates:
            learning = update.training_state
            assert learning.primary.l.grad is not None
        recurrent_update, control_update = updates[0], updates[-1]
        assert bool(control_update.training_state.bias.grad.ne(0).any())
        with torch.no_grad():
            recurrent_update.training_state.bias.add_(.15)
            control_update.training_state.bias.add_(.2)
        recurrent_update.publish()
        control_update.publish()
    assert owners[0].revision == owners[-1].revision == 1
    with torch.no_grad():
        updated_hidden, before = controller(inputs.detach(), state=state.detach(), elapsed=.4)
        assert not torch.equal(updated_hidden, original_hidden)
        assert not torch.equal(before["retention"], original_controls["retention"])
        weights.evict(owners[0])
        weights.evict(owners[-1])
        _, after = controller(inputs.detach(), state=state.detach(), elapsed=.4)
    for name in before:
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)


def test_owned_closure_refuses_replaced_leaf_and_duplicate_construction(weights):
    from omni_core.mini_native_liquid import mini_liquid_owners

    controller = build(weights, "cfc")
    with pytest.raises(ValueError, match="existing owner"):
        build(weights, "cfc")
    controller.cell.candidate = torch.nn.Linear(64, 32)
    with pytest.raises(RuntimeError, match="owned"):
        mini_liquid_owners(controller)


def test_unissued_controller_cannot_claim_mini_ownership():
    from omni_core.mini_native_liquid import mini_liquid_owners

    with pytest.raises(ValueError, match="trusted Mini liquid"):
        mini_liquid_owners(LiquidController(2))


def test_controller_keeps_literal_control_interpretation_and_zero_initial_state(weights):
    controller = build(weights, "cfc")
    inputs = torch.linspace(-.2, .2, 64).reshape(2, 32)
    with torch.inference_mode():
        hidden, controls = controller(inputs, elapsed=.3)
        explicit, _ = controller(inputs, state=torch.zeros((2, 32)), elapsed=.3)
        raw = controller.controls(hidden).sigmoid()
    torch.testing.assert_close(hidden, explicit, rtol=0, atol=0)
    torch.testing.assert_close(controls["retention"], raw[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(controls["threshold_offset"], (raw[:, 1] - .5) * .3, rtol=0, atol=0)
    torch.testing.assert_close(controls["noise_scale"], .25 + raw[:, 2] * 1.5, rtol=0, atol=0)
    torch.testing.assert_close(controls["ponder_scale"], .5 + raw[:, 3] * 2.5, rtol=0, atol=0)
