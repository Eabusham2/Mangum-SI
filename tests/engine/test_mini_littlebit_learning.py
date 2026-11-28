import math
import sys
import unittest
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


ENGINE = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from omni_core.mini_littlebit_learning import (
    MiniQATLinear,
    MiniQATPath,
    TiledWeight,
    dual_svid_initialize,
    littlebit_linear,
)
from omni_core.mini_littlebit import MiniLayout, reference_forward
from omni_core.mini_littlebit_state import freeze_mini_training_state, restore_mini_training_state


def _tensor(data):
    return torch.tensor(data, dtype=torch.float64, requires_grad=True)


class _RejectDenseWeight(TorchDispatchMode):
    def __init__(self, rows, cols):
        self.shapes = {(rows, cols), (cols, rows)}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        outputs = result if isinstance(result, (tuple, list)) else (result,)
        for output in outputs:
            if isinstance(output, torch.Tensor) and tuple(output.shape) in self.shapes:
                raise AssertionError(f"{func} materialized a dense weight: {output.shape}")
        return result


class MiniLittleBitLearningTests(unittest.TestCase):
    def test_canonical_factor_and_master_streams_restore_independent_learning(self):
        layout = MiniLayout(2, 3, (1,))
        fp32 = lambda value: torch.tensor(value, dtype=torch.float32, requires_grad=True)
        state = MiniQATLinear(MiniQATPath(
            fp32([2, 3]), fp32([1, 2, 3]), fp32([4]), fp32([[0], [-0.01]]), fp32([[0, -0.01, 0.01]])))
        initial = freeze_mini_training_state(layout, state)
        self.assertEqual(len(initial.masters), 44)
        self.assertEqual(reference_forward(layout, initial.packed_weights, (4, 5, 6)), (96, -144))
        fork = restore_mini_training_state(initial)
        x = fp32([[4, 5, 6]])
        littlebit_linear(x, fork).square().sum().backward()
        for base, copy in zip(state.parameters(), fork.parameters()):
            self.assertTrue(torch.equal(base, copy))
            with torch.no_grad():
                copy.add_(copy.grad, alpha=-1e-7)
        committed = freeze_mini_training_state(layout, fork)
        self.assertNotEqual(committed.masters, initial.masters)
        self.assertEqual(freeze_mini_training_state(layout, state), initial)
        reloaded = restore_mini_training_state(committed)
        for saved, loaded in zip(fork.parameters(), reloaded.parameters()):
            self.assertTrue(torch.equal(saved, loaded))

    def test_restore_refuses_a_packed_factor_that_does_not_match_its_master(self):
        from dataclasses import replace
        layout = MiniLayout(1, 2, (1,))
        fp32 = lambda value: torch.tensor(value, dtype=torch.float32)
        state = MiniQATLinear(MiniQATPath(fp32([1]), fp32([1, 1]), fp32([1]), fp32([[1]]), fp32([[1, -1]])))
        initial = freeze_mini_training_state(layout, state)
        changed = initial.packed_weights[:-1] + bytes((initial.packed_weights[-1] ^ 1,))
        with self.assertRaisesRegex(ValueError, "master"):
            restore_mini_training_state(replace(initial, packed_weights=changed))

    def test_restore_detects_same_sign_master_corruption(self):
        from dataclasses import replace
        import struct
        layout = MiniLayout(1, 1, (1,))
        f32 = lambda value: torch.tensor(value, dtype=torch.float32)
        initial = freeze_mini_training_state(layout, MiniQATLinear(
            MiniQATPath(f32([1]), f32([1]), f32([1]), f32([[0.01]]), f32([[0.01]]))))
        altered = initial.masters[:-4] + struct.pack("<f", 0.02)
        with self.assertRaisesRegex(ValueError, "master.*digest"):
            restore_mini_training_state(replace(initial, masters=altered))

    def test_smoothsign_training_uses_published_half_scales_and_preserves_gradient(self):
        path = MiniQATPath(_tensor([1e-8]), _tensor([1]), _tensor([1]), _tensor([[0.001]]), _tensor([[0.001]]))
        y = littlebit_linear(_tensor([3]), MiniQATLinear(path))
        self.assertEqual(y.item(), 0.0)
        y.sum().backward()
        self.assertEqual(path.h.grad.item(), 3.0)

    def test_zero_birth_weight_starts_at_zero_but_is_trainable(self):
        state = dual_svid_initialize(torch.zeros((4, 5), dtype=torch.float64), 2, seed=95)
        output = littlebit_linear(torch.ones(5, dtype=torch.float64), state)
        self.assertTrue(torch.equal(output, torch.zeros_like(output)))
        output.sum().backward()
        self.assertGreater(state.primary.l.grad.abs().sum().item(), 0.0)

    def test_binary_forward_and_smoothsign_backward_match_hand_calculation(self):
        path = MiniQATPath(
            h=_tensor([2, 3]),
            g=_tensor([1, 2, 3]),
            l=_tensor([4]),
            u=_tensor([[0], [-0.01]]),
            v=_tensor([[0, -0.01, 0.01]]),
        )
        bias = _tensor([1, -1])
        x = _tensor([[4, 5, 6]])
        with _RejectDenseWeight(2, 3):
            y = littlebit_linear(x, MiniQATLinear(path, bias=bias))
            y.sum().backward()
        torch.testing.assert_close(y, _tensor([[97, -145]]))
        slope = 1 / math.cosh(1) ** 2
        torch.testing.assert_close(path.u.grad, _tensor([[9600], [14400 * slope]]))
        torch.testing.assert_close(path.v.grad, _tensor([[-1600, -4000 * slope, -7200 * slope]]))
        torch.testing.assert_close(path.h.grad, _tensor([48, -48]))
        torch.testing.assert_close(path.g.grad, _tensor([-16, 20, -24]))
        torch.testing.assert_close(path.l.grad, _tensor([-12]))
        torch.testing.assert_close(x.grad, _tensor([[-4, 8, -12]]))
        torch.testing.assert_close(bias.grad, _tensor([1, 1]))

    def test_residual_path_trains_from_observed_targets_with_primary_path(self):
        primary = MiniQATPath(
            _tensor([2, 3]), _tensor([1, 2, 3]), _tensor([0.75]),
            _tensor([[0.01], [-0.01]]), _tensor([[0.01, -0.01, 0.01]]),
        )
        residual = MiniQATPath(
            _tensor([3, 2]), _tensor([2, 1, 1]), _tensor([0.5]),
            _tensor([[-0.01], [0.01]]), _tensor([[0.01, 0.01, 0.01]]),
        )
        state = MiniQATLinear(primary, residual, _tensor([1, -1]))
        x = _tensor([[[1, 2, 3]]]).detach()
        target = _tensor([[[2, -1]]]).detach()
        torch.testing.assert_close(littlebit_linear(x, state), _tensor([[[-0.5, -7.5]]]))
        params = tuple(state.parameters())
        self.assertEqual(len(params), 11)
        loss = (littlebit_linear(x, state) - target).square().mean()
        loss.backward()
        for param in params:
            self.assertTrue(param.is_leaf)
            self.assertIsNotNone(param.grad)
            self.assertTrue(bool(param.grad.isfinite().all()))
            self.assertGreater(float(param.grad.abs().sum()), 0)
        with torch.no_grad():
            for param in params:
                param.add_(param.grad, alpha=-1e-6 if param.ndim == 2 else -2e-4)
            updated_loss = (littlebit_linear(x, state) - target).square().mean()
        self.assertLess(updated_loss.item(), loss.detach().item())

    def test_projected_initialization_recovers_rank_one_without_dense_allocation(self):
        left, right = _tensor([5, -3, 2, 1]).detach(), _tensor([1, -4, 3, -2, 5]).detach()
        queries = []

        def read_tile(rows, cols):
            self.assertLessEqual(rows.stop - rows.start, 2)
            self.assertLessEqual(cols.stop - cols.start, 3)
            queries.append((rows.start, cols.start))
            return left[rows, None] * right[None, cols]

        shape = (left.numel(), right.numel())
        source = TiledWeight(*shape, read_tile, dtype=torch.float64)
        rng = torch.get_rng_state()
        with _RejectDenseWeight(*shape):
            first = dual_svid_initialize(source, 1, seed=134, tile_rows=2, tile_cols=3)
            second = dual_svid_initialize(source, 1, seed=134, tile_rows=2, tile_cols=3)
            output = littlebit_linear(_tensor([[1, 2, 3, 4, 5]]), first)
        self.assertEqual(set(queries), {(0, 0), (0, 3), (2, 0), (2, 3)})
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for one, two in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(one, two))
        torch.testing.assert_close(output, _tensor([[95, -57, 38, 19]]), rtol=1e-3, atol=0)

    def test_residual_dual_svid_initializes_the_error_not_a_second_source_copy(self):
        # Two orthogonal sign patterns with unequal singular values, both rank-one representable.
        p = _tensor([1, 1, 1, 1]).detach()
        r = _tensor([1, -1, -1, 1]).detach()
        q = _tensor([1, 1, 1, 1, 0]).detach()
        s = _tensor([1, -1, -1, 1, 0]).detach()
        source = 4 * p[:, None] * q + 1.5 * r[:, None] * s
        x = _tensor([[1, 0, 0, 0, 0], [1, 1, 1, 1, 1]]).detach()
        with _RejectDenseWeight(4, 5):
            state = dual_svid_initialize(source, 1, residual_rank=1, seed=45, tile_rows=2)
            output = littlebit_linear(x, state)
        self.assertIsNotNone(state.residual)
        torch.testing.assert_close(output, _tensor([[5.5, 2.5, 2.5, 5.5], [16, 16, 16, 16]]), rtol=1e-3, atol=0)

    def test_rejects_invalid_rank_and_nonfinite_source_tiles(self):
        weight = _tensor([[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            dual_svid_initialize(weight, 3)
        with self.assertRaises(ValueError):
            dual_svid_initialize(_tensor([[1, float("nan")], [3, 4]]), 1)


if __name__ == "__main__":
    unittest.main()
