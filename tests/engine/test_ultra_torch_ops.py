"""Tiny CPU convolution/gain oracles, not brain/model instances or device tests."""
from __future__ import annotations

import copy
import importlib
import math
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F


PACKAGE = "_omni_ultra_torch_ops_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
ops = importlib.import_module(PACKAGE + ".ultra_torch_ops")
base = importlib.import_module(PACKAGE + ".ultra_torch")
codec = importlib.import_module(PACKAGE + ".ultra_connections")
temporal = importlib.import_module(PACKAGE + ".ultra_temporal")


def packed(rows, columns, zero=False):
    return codec.UltraConnectionMatrix.from_values(rows, columns,
        (0 if zero else (-1, 0, 1)[index % 3] for index in range(rows * columns)),
        (1 if zero else 1 + index % 26 for index in range(rows * columns)))


def dense(matrix):
    values = torch.tensor(matrix.decode_tile(0, matrix.rows, 0, matrix.columns), dtype=torch.float64)
    for contact in matrix.parallel.iter_contacts():
        values[contact.row, contact.column] += contact.weight
    return values


def make_conv(dimensions, transposed=False, *, channels=(2, 2), kernel=None, bias=True,
              zero=False, owner_id="brain/conv", scale=0.25, resources=None, **options):
    kernel = (2,) * dimensions if kernel is None else kernel
    kernel = (kernel,) * dimensions if type(kernel) is int else tuple(kernel)
    groups = options.get("groups", 1)
    inc, outc = channels
    rows, columns = ((outc * math.prod(kernel), inc // groups) if transposed else
                     (outc, inc // groups * math.prod(kernel)))
    matrix = packed(rows, columns, zero)
    if not zero:
        matrix = matrix.with_parallel_contact(rows - 1, columns - 1, sign=1, strength=23)
    companion = packed(1, outc, zero) if bias else None
    canonical = base.UltraTorchMatrixOwner(owner_id, matrix, bias=companion, scale=scale,
                                           learning_rate=1, resources=resources)
    cls = getattr(ops, f"UltraPackedConv{'Transpose' if transposed else ''}{dimensions}d")
    return cls(canonical, inc, outc, kernel, **options)


def oracle(module, inputs, requires_weight_grad=False):
    weights = dense(module.owner.matrix)
    if module.transposed:
        spatial_axes = tuple(range(2, module.dimensions + 2))
        weights = weights.reshape(module.groups, module.out_per_group, *module.kernel_size, module.in_per_group)
        weights = weights.permute(0, module.dimensions + 2, 1, *spatial_axes).reshape(module.in_channels, module.out_per_group, *module.kernel_size)
    else:
        weights = weights.reshape(module.out_channels, module.in_per_group, *module.kernel_size)
    weights = (weights * module.owner.scale).detach().requires_grad_(requires_weight_grad)
    bias = None if module.owner.bias_matrix is None else (dense(module.owner.bias_matrix).flatten() * module.owner.scale).detach().requires_grad_(requires_weight_grad)
    values, padding = inputs, module.padding
    if module.transposed:
        output = getattr(F, f"conv_transpose{module.dimensions}d")(values, weights, bias, module.stride,
            padding, module.output_padding, module.groups, module.dilation)
    else:
        if module.padding_mode != "zeros":
            pairs = module._geometry(inputs)[2]
            arguments = tuple(value for pair in reversed(pairs) for value in pair)
            values = F.pad(values, arguments, mode=module.padding_mode)
            padding = 0
        output = getattr(F, f"conv{module.dimensions}d")(values, weights, bias, module.stride,
            padding, module.dilation, module.groups)
    return output, weights, bias


class QuotaFailure(RuntimeError): pass


class Ledger:
    def __init__(self): self.held, self.serial, self.fail_label, self.fail_serial = {}, 0, None, None
    def reserve(self, size, label):
        if self.serial + 1 == self.fail_serial or (self.fail_label and self.fail_label in label): raise QuotaFailure(label)
        self.serial += 1
        self.held[self.serial] = size
        return self.serial
    def release(self, token):
        if token not in self.held: raise AssertionError("operator quota released twice")
        del self.held[token]
    def hooks(self): return temporal.ResourceHooks(self.reserve, self.release)


class UltraConvolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_all_six_operator_forwards_and_input_adjoints_match_small_dense_oracles(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                settings = {"stride": 2, "padding": 1}
                if transposed: settings["output_padding"] = 1
                module = make_conv(dimensions, transposed, **settings).eval()
                shape = (1, 2, *((3,) * dimensions))
                values = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape).div_(7).requires_grad_(True)
                expected_input = values.detach().clone().requires_grad_(True)
                expected, _, _ = oracle(module, expected_input)
                before = module.owner.get_extra_state()
                with self.subTest(dimensions=dimensions, transposed=transposed):
                    actual = module(values)
                    self.assertTrue(torch.allclose(actual, expected, atol=1e-11, rtol=1e-11))
                    downstream = torch.arange(actual.numel(), dtype=torch.float64).reshape_as(actual).add_(1).div_(13)
                    actual.backward(downstream)
                    expected.backward(downstream)
                    self.assertTrue(torch.allclose(values.grad, expected_input.grad, atol=1e-10, rtol=1e-10))
                    self.assertEqual(module.owner.get_extra_state(), before)

    def test_grouped_depthwise_and_dilated_layouts_match_for_both_directions(self):
        for dimensions in (1, 2):
            for transposed in (False, True):
                module = make_conv(dimensions, transposed, channels=(2, 4), groups=2, dilation=2,
                                   padding=1, stride=1).eval()
                shape = (1, 2, *((4,) * dimensions))
                values = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape).div_(9).requires_grad_(True)
                reference = values.detach().clone().requires_grad_(True)
                expected, _, _ = oracle(module, reference)
                actual = module(values)
                with self.subTest(dimensions=dimensions, transposed=transposed):
                    self.assertTrue(torch.allclose(actual, expected, atol=1e-11, rtol=1e-11))
                    actual.sum().backward()
                    expected.sum().backward()
                    self.assertTrue(torch.allclose(values.grad, reference.grad, atol=1e-11, rtol=1e-11))

    def test_padding_modes_and_asymmetric_same_padding_have_exact_scatter_adjoints(self):
        for mode in ("zeros", "reflect", "replicate", "circular"):
            for padding in (1, "same"):
                module = make_conv(2, padding=padding, padding_mode=mode).eval()
                values = torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(1, 2, 3, 4).div_(7).requires_grad_(True)
                reference = values.detach().clone().requires_grad_(True)
                expected, _, _ = oracle(module, reference)
                actual = module(values)
                with self.subTest(mode=mode, padding=padding):
                    self.assertTrue(torch.allclose(actual, expected, atol=1e-11, rtol=1e-11))
                    actual.sum().backward()
                    expected.sum().backward()
                    self.assertTrue(torch.allclose(values.grad, reference.grad, atol=1e-11, rtol=1e-11))

    def test_small_conv_and_transpose_gradients_pass_finite_difference_check(self):
        for transposed in (False, True):
            module = make_conv(1, transposed, channels=(1, 1), bias=False, padding=1, scale=0.37).eval()
            values = torch.tensor([[[0.13, -0.29, 0.41]]], dtype=torch.float64, requires_grad=True)
            with self.subTest(transposed=transposed):
                self.assertTrue(torch.autograd.gradcheck(module, (values,), eps=1e-6, atol=1e-7, rtol=1e-6))

    def test_backward_teaches_all_six_packed_operators_including_transpose_bias(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                module = make_conv(dimensions, transposed, channels=(1, 1), kernel=1, zero=True, scale=1)
                values = torch.ones((1, 1, *((2,) * dimensions)), dtype=torch.float64)
                initial = module.owner.get_extra_state()
                loss = (module(values) - 1).square().mean()
                loss.backward()
                with self.subTest(dimensions=dimensions, transposed=transposed):
                    self.assertNotEqual(module.owner.get_extra_state(), initial)
                    self.assertEqual(module.owner.matrix.contact(0, 0).weight, 2)
                    self.assertEqual(module.owner.bias_matrix.contact(0, 0).weight, 2)
                    self.assertEqual(module.owner.revision, 1)
                    self.assertEqual(tuple(module.parameters()), ())

    def test_spatial_weight_credit_matches_actual_dense_gradient_coordinates(self):
        for transposed in (False, True):
            module = make_conv(2, transposed, channels=(1, 1), zero=True, bias=False, scale=1)
            values = torch.tensor([[[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]]], dtype=torch.float64)
            expected, weights, _ = oracle(module, values, requires_weight_grad=True)
            expected.sum().backward()
            module(values).sum().backward()
            gradient = weights.grad
            if transposed:
                # Native transpose rows are output-channel/kernel first.
                gradient = gradient.permute(1, 2, 3, 0).reshape(module.owner.matrix.shape)
            else:
                gradient = gradient.reshape(module.owner.matrix.shape)
            for row in range(module.owner.matrix.rows):
                for column in range(module.owner.matrix.columns):
                    self.assertLess(module.owner.matrix.contact(row, column).weight, 0)
                    self.assertGreater(float(gradient[row, column]), 0)

    def test_position_tiles_never_gather_the_whole_im2col_window(self):
        module = make_conv(1, channels=(1, 1), kernel=3, bias=False).eval()
        values = torch.arange(21, dtype=torch.float64).view(1, 1, 21)
        sizes, original = [], module._input_tile
        def record(*arguments):
            result = original(*arguments)
            sizes.append(tuple(result.shape))
            return result
        with patch.object(ops, "_POSITION_TILE", 2), patch.object(ops, "_COLUMN_TILE", 2), patch.object(module, "_input_tile", record):
            actual = module(values)
        expected, _, _ = oracle(module, values)
        self.assertTrue(torch.equal(actual, expected))
        self.assertGreater(len(sizes), 4)
        self.assertTrue(all(rows <= 2 and columns <= 2 for rows, columns in sizes))

    def test_noncontiguous_inputs_and_empty_batch_are_supported_without_mutation(self):
        module = make_conv(2).eval()
        values = torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(1, 2, 3, 4).transpose(-1, -2)
        expected, _, _ = oracle(module, values)
        self.assertTrue(torch.allclose(module(values), expected, atol=1e-11, rtol=1e-11))
        module.train()
        before = module.owner.get_extra_state()
        output = module(torch.empty((0, 2, 3, 3), dtype=torch.float64))
        self.assertEqual(output.shape, (0, 2, 2, 2))
        output.sum().backward()
        self.assertEqual(module.owner.get_extra_state(), before)

    def test_late_bias_failure_does_not_commit_weight_or_eligibility(self):
        module = make_conv(1, channels=(1, 1), kernel=1, zero=True, scale=1)
        before = module.owner.get_extra_state()
        original = codec.UltraConnectionMatrix.apply_eligibility
        calls = []
        def fail_bias(matrix, values, **options):
            calls.append(1)
            if len(calls) == 2: raise RuntimeError("bias candidate failure")
            return original(matrix, values, **options)
        with patch.object(codec.UltraConnectionMatrix, "apply_eligibility", fail_bias):
            with self.assertRaisesRegex(RuntimeError, "bias candidate"):
                module(torch.ones((1, 1, 2))).sum().backward()
        self.assertEqual(module.owner.get_extra_state(), before)

    def test_convolution_gather_quota_failure_leaves_owner_unchanged(self):
        ledger = Ledger()
        module = make_conv(1, resources=ledger.hooks())
        before, held = module.owner.get_extra_state(), dict(ledger.held)
        ledger.fail_label = "convolution gather/projection"
        with self.assertRaises(QuotaFailure): module(torch.ones((1, 2, 3)))
        self.assertEqual(module.owner.get_extra_state(), before)
        self.assertEqual(ledger.held, held)

    def test_input_gradient_uses_old_contacts_after_intervening_learning(self):
        module = make_conv(1, channels=(1, 1), kernel=1, zero=True, bias=False, scale=1)
        values = torch.ones((1, 1, 2), dtype=torch.float64, requires_grad=True)
        old = module(values)
        module.learn_from_gradient(values.detach(), torch.ones_like(values))
        self.assertNotEqual(module.owner.matrix.contact(0, 0).weight, 0)
        old.sum().backward()
        self.assertTrue(torch.equal(values.grad, torch.zeros_like(values)))

    def test_invalid_geometry_and_explicit_output_size_fail_clearly(self):
        with self.assertRaises(ValueError): make_conv(1, groups=3)
        with self.assertRaises(ValueError): make_conv(1, padding="same", stride=2)
        with self.assertRaises(ValueError): make_conv(1, True, output_padding=2, stride=1)
        with self.assertRaises(ValueError): make_conv(1, True, padding_mode="reflect")
        with self.assertRaises(ValueError):
            ops.UltraPackedConv1d(base.UltraTorchMatrixOwner("bad", packed(2, 2)), 2, 2, 2)
        module = make_conv(1, True)
        with self.assertRaises(ValueError): module(torch.ones((1, 2, 3)), output_size=[6])


class UltraGainAndTransactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_gain_rms_and_scalar_match_the_native_fixed_base_conventions(self):
        matrix = packed(1, 3)
        gain_owner = base.UltraTorchMatrixOwner("gain", matrix, scale=0.125)
        gain = ops.UltraPackedGain(gain_owner).eval()
        rms = ops.UltraRMSNorm(gain_owner, eps=1e-6).eval()
        values = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float64, requires_grad=True)
        offset = (dense(matrix).float().squeeze(0) * 0.125).double()
        self.assertTrue(torch.equal(gain(values), values * (1 + offset)))
        expected = values * torch.rsqrt(values.float().square().mean(-1, keepdim=True).double() + 1e-6) * (1 + offset)
        self.assertTrue(torch.equal(rms(values), expected))
        scalar_owner = base.UltraTorchMatrixOwner("scalar", matrix, scale=0.025)
        scalar = ops.UltraPackedScalar(scalar_owner, base=0.12).eval()
        expected_scalar = torch.tanh(torch.tensor(0.12, dtype=torch.float32) + (dense(matrix).float() * 0.025).sum())
        self.assertEqual(float(scalar()), float(expected_scalar))

    def test_gain_rms_and_scalar_backward_change_only_packed_authority(self):
        for kind in ("gain", "rms", "scalar"):
            owner = base.UltraTorchMatrixOwner(kind, packed(1, 2, True), scale=0.5, learning_rate=1)
            module = ops.UltraPackedScalar(owner, base=0.1) if kind == "scalar" else (ops.UltraRMSNorm(owner) if kind == "rms" else ops.UltraPackedGain(owner))
            before = owner.get_extra_state()
            output = module() if kind == "scalar" else module(torch.ones((1, 2)))
            (output.sum() * 10).backward()
            self.assertNotEqual(owner.get_extra_state(), before)
            self.assertEqual(tuple(module.parameters()), ())

    def test_multi_owner_transaction_commit_and_discard_are_explicit_and_exact(self):
        first = base.UltraTorchMatrixOwner("first", packed(1, 1, True), learning_rate=1)
        second = base.UltraTorchMatrixOwner("second", packed(1, 1, True), learning_rate=1)
        before = first.get_extra_state(), second.get_extra_state()
        transaction = ops.UltraLearningTransaction([first, second, first]).begin()
        first.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        second.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        transaction.discard()
        self.assertEqual((first.get_extra_state(), second.get_extra_state()), before)
        with ops.UltraLearningTransaction([first, second]):
            first.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
            second.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertEqual(first.matrix.contact(0, 0).weight, -1)
        self.assertEqual(second.matrix.contact(0, 0).weight, -1)

    def test_failure_in_a_later_owner_rolls_back_all_prior_owner_learning(self):
        first = base.UltraTorchMatrixOwner("first", packed(1, 1, True), learning_rate=1)
        second = base.UltraTorchMatrixOwner("second", packed(1, 1, True), learning_rate=1)
        before = first.get_extra_state(), second.get_extra_state()
        with self.assertRaisesRegex(RuntimeError, "later owner"):
            with ops.UltraLearningTransaction([first, second]):
                first.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
                raise RuntimeError("later owner failed")
        self.assertEqual((first.get_extra_state(), second.get_extra_state()), before)

    def test_later_failure_restores_prior_resistance_rows_policy_and_pending_events(self):
        first = base.UltraTorchMatrixOwner("first", packed(1, 1, True), bias=packed(1, 1, True), learning_rate=1)
        second = base.UltraTorchMatrixOwner("second", packed(1, 1, True), learning_rate=1)
        first.configure_packed_stability(enabled=True, strength=0.025)
        first.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)), use_bias=True)
        before = first.get_extra_state(), second.get_extra_state()
        with self.assertRaisesRegex(RuntimeError, "second owner"):
            with ops.UltraLearningTransaction([first, second]):
                first.configure_packed_stability(enabled=True, strength=0.05)
                first.learn_from_gradient(torch.ones((1, 1)), torch.full((1, 1), -32.0), use_bias=True)
                self.assertNotEqual(first.get_extra_state()["row_stability"], before[0]["row_stability"])
                self.assertEqual(first.drain_packed_stability_events(), 2)
                raise RuntimeError("second owner failed after prior plasticity")
        self.assertEqual((first.get_extra_state(), second.get_extra_state()), before)

    def test_transaction_reservation_failure_releases_prior_snapshots_and_locks(self):
        ledger = Ledger()
        first = base.UltraTorchMatrixOwner("first", packed(1, 1, True), resources=ledger.hooks())
        second = base.UltraTorchMatrixOwner("second", packed(1, 1, True), resources=ledger.hooks())
        before = dict(ledger.held)
        ledger.fail_serial = ledger.serial + 2  # Fail only after the first owner was reserved.
        with self.assertRaises(QuotaFailure): ops.UltraLearningTransaction([first, second]).begin()
        self.assertEqual(ledger.held, before)
        ledger.fail_serial = None
        with ops.UltraLearningTransaction([first, second]): pass
        self.assertEqual(ledger.held, before)

    def test_transaction_cannot_be_finished_from_another_thread(self):
        owner = base.UltraTorchMatrixOwner("owner", packed(1, 1, True))
        transaction = ops.UltraLearningTransaction([owner]).begin()
        errors = []
        def finish():
            try: transaction.commit()
            except RuntimeError as error: errors.append(str(error))
        thread = threading.Thread(target=finish)
        thread.start()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(transaction.active)
        self.assertEqual(len(errors), 1)
        self.assertIn("owning thread", errors[0])
        transaction.discard()

    def test_discard_invalidates_abandoned_graph_learning(self):
        owner = base.UltraTorchMatrixOwner("owner", packed(1, 1, True), learning_rate=1)
        layer = base.UltraPackedLinear(owner)
        transaction = ops.UltraLearningTransaction([owner]).begin()
        abandoned = layer(torch.ones((1, 1)))
        transaction.discard()
        before = owner.get_extra_state()
        with self.assertRaisesRegex(ValueError, "predates"):
            abandoned.sum().backward()
        self.assertEqual(owner.get_extra_state(), before)


if __name__ == "__main__": unittest.main()
