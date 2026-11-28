from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from pathlib import Path
import struct
import sys

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ENGINE = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from omni_core.basic_brain_factory import build_basic_brain_plan, basic_brain_plan_record
from omni_core.config import OmniConfig
from omni_core.mini_littlebit import reference_forward
from omni_core.mini_littlebit_learning import littlebit_linear
from omni_core.mini_littlebit_state import restore_mini_training_state
from omni_core.offload import ResourcePolicy, ResourceReading, NeuralStateResourcePause, GIB, MIB
from omni_core.shared_resource_ledger import SharedResourceLedger


@pytest.fixture(scope="module")
def plan():
    return basic_brain_plan_record(build_basic_brain_plan(OmniConfig(liquid_mode="ltc")))


def _recipe(plan, name, *, padding_idx=None):
    from omni_core.mini_projection_birth import MiniProjectionBirthRecipe
    record = next(owner.copy() for owner in plan["owners"] if owner["qualifiedName"] == name)
    return MiniProjectionBirthRecipe.from_basic_owner(record,
        seed=plan["nonModuleLearnedMemory"]["seed"], padding_idx=padding_idx), record


def _policy(tmp_path):
    reading = ResourceReading(16 * GIB, 14 * GIB, 128 * MIB, 100 * GIB, 90 * GIB)
    ledger = SharedResourceLedger(tmp_path / "quota.sqlite3")
    return ResourcePolicy(tmp_path, reading_provider=lambda: reading, shared_ledger=ledger)


class _ForbidDense(TorchDispatchMode):
    def __init__(self, rows, cols):
        self.shapes = {(rows, cols), (cols, rows)}

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        outputs = result = fn(*args, **(kwargs or {}))
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)
        for output in outputs:
            if isinstance(output, torch.Tensor):
                assert tuple(output.shape) not in self.shapes, f"{fn} formed a dense projection"
        return result


def test_fitted_birth_is_nonzero_trainable_deterministic_and_uses_rcc(plan, tmp_path):
    from omni_core.mini_projection_birth import initialize_mini_projection, projection_birth_memory
    recipe, original = _recipe(plan, "idea_adapter.0")
    original["weightInitialLevel"] = 0
    with pytest.raises(FrozenInstanceError):
        recipe.weight_initial_level = 0
    policy = _policy(tmp_path)
    rng = torch.random.get_rng_state().clone()
    memory = projection_birth_memory(recipe)
    with _ForbidDense(recipe.rows, recipe.cols):
        with initialize_mini_projection(recipe, reserve_ram=policy.reserve_ram) as actual:
            assert policy.shared_ledger.status()["ramEscrowBytes"] == memory.reservation_bytes
            assert len(actual.packed_weights) + len(actual.packed_bias) + len(actual.masters) == memory.stream_bytes
            assert actual.packed_bias == b"\0" * (2 * recipe.rows)
            x = torch.ones(recipe.cols)
            restored = restore_mini_training_state(actual)
            output = littlebit_linear(x, restored)
            assert torch.isfinite(output).all() and output.abs().sum() > 0
            target = reference_forward(actual.layout, actual.packed_weights, x.tolist())
            torch.testing.assert_close(output, torch.tensor(target), rtol=1e-4, atol=1e-6)
            output.square().sum().backward()
            assert restored.primary.l.grad.abs().sum() > 0
        assert policy.shared_ledger.status()["ramEscrowBytes"] == 0
        with initialize_mini_projection(recipe, reserve_ram=lambda size, purpose: nullcontext()) as again:
            assert again == actual
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_zero_birth_remains_trainable(plan):
    from omni_core.mini_projection_birth import initialize_mini_projection
    recipe, _ = _recipe(plan, "liquid.cell.capacitance_logit")
    with initialize_mini_projection(recipe, reserve_ram=lambda size, purpose: nullcontext()) as streams:
        assert streams.packed_bias is None
        frozen = restore_mini_training_state(streams)
        logits = littlebit_linear(torch.ones(recipe.cols), frozen)
        assert torch.count_nonzero(logits) == 0
        logits.sum().backward()
        assert torch.count_nonzero(frozen.primary.l.grad) > 0


def test_tiled_recipe_commutes_with_order_and_honors_embedding_padding(plan):
    from omni_core.mini_projection_birth import _read_birth_tile
    recipe, record = _recipe(plan, "decoder.embedding.owner", padding_idx=0)
    a = _read_birth_tile(recipe, slice(0, 3), slice(4, 14))
    b1 = _read_birth_tile(recipe, slice(0, 3), slice(4, 8))
    b2 = _read_birth_tile(recipe, slice(0, 3), slice(8, 14))
    torch.testing.assert_close(a, torch.cat((b1, b2), dim=1), rtol=0, atol=0)
    assert torch.count_nonzero(a[0]) == 0
    scale = struct.unpack("<e", struct.pack("<H", record["scaleBits"]))[0]
    assert set(a[1:].flatten().tolist()) == {-scale, 0.0, scale}
    other, _ = _recipe(plan, "decoder.global_workspace.latent_table.owner")
    assert not torch.equal(a[1:], _read_birth_tile(other, slice(1, 3), slice(4, 14)))
    with pytest.raises(ValueError):
        _read_birth_tile(recipe, slice(0, recipe.rows), slice(0, recipe.cols))


def test_fixed_negative_birth_fits_its_recipe_scale(plan):
    from omni_core.mini_projection_birth import initialize_mini_projection
    recipe, record = _recipe(plan, "liquid.cell.leak_logit")
    scale = struct.unpack("<e", struct.pack("<H", record["scaleBits"]))[0]
    with initialize_mini_projection(recipe, reserve_ram=lambda size, purpose: nullcontext()) as streams:
        result = reference_forward(streams.layout, streams.packed_weights, (1.0,))
    assert result == pytest.approx((-scale,) * recipe.rows, rel=0.001)


def test_recipe_rejects_inconsistent_basic_record(plan):
    from omni_core.mini_projection_birth import MiniProjectionBirthRecipe
    recipe, record = _recipe(plan, "idea_adapter.0")
    for broken in (dict(record, bias=1), dict(record, scaleBits=0x7c00),
                   dict(record, rows=record["rows"] + 1), dict(record, biasInitialLevel=True)):
        with pytest.raises(ValueError):
            MiniProjectionBirthRecipe.from_basic_owner(broken, seed=recipe.seed)


def test_rcc_refusal_does_not_yield_a_candidate(plan, tmp_path):
    from omni_core.mini_projection_birth import initialize_mini_projection
    policy = _policy(tmp_path)
    policy.shared_ledger.set_ram_ceiling(1)
    recipe, _ = _recipe(plan, "idea_adapter.0")
    with pytest.raises(NeuralStateResourcePause):
        with initialize_mini_projection(recipe, reserve_ram=policy.reserve_ram):
            pytest.fail("a refused birth published candidate streams")
    assert policy.shared_ledger.status()["ramEscrowBytes"] == 0
