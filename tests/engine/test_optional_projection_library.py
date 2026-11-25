"""CPU-only contracts for the actual bounded Ultra device-library ABI."""
import importlib
from pathlib import Path
import sys
import types
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "optional_projection_abi_fixture"
namespace = types.ModuleType(PACKAGE); namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
L = importlib.import_module(PACKAGE + ".optional_projection_library")
K = importlib.import_module(PACKAGE + ".optional_packed_kernels")


def control(values):
    return L.bind_control_tensor(torch.tensor(values, dtype=torch.int32), values)


def packed(values, bits, padding=0):
    return torch.tensor(list(K._fixture_stream(values, bits, padding=padding)), dtype=torch.uint8)


class OptionalProjectionABICases(unittest.TestCase):
    def test_closed_ultra_surface_goldens_are_real_numerical_checks_not_codec_name_flags(self):
        checks = []
        def upload(values, dtype, shape=None):
            value = torch.tensor(values, dtype=dtype)
            return value if shape is None else value.reshape(shape)
        def checked(actual, expected, label):
            self.assertTrue(torch.equal(actual, expected), label)
            checks.append(label)
        L.qualify_projection_library(upload, checked, "cpu")
        self.assertGreaterEqual(len(checks), 6)
        self.assertTrue(any("storage views" in label for label in checks))

    def test_actual_projection_and_adjoint_abi_keep_raw_strength26(self):
        library = L.OptionalProjectionLibrary("cpu")
        signs = packed([[0, 2, 1], [2, 0, 2]], 2, 0x55)
        strengths = packed([[25, 1, 8], [0, 24, 2]], 5)
        weights = torch.tensor([[-26., 2., 0.], [1., -25., 3.]])
        incoming = torch.tensor([[.25, -.5, 2.], [1., 2., -.25]])
        output = torch.empty(2, 2)
        shape = control([3, 2, 2])
        library.ultra26_forward_f32(output, incoming, signs, strengths, shape, threads=4)
        self.assertTrue(torch.equal(output, incoming @ weights.T))
        gradient = torch.tensor([[.5, -.25], [.125, .25]])
        adjoint = torch.empty(2, 3)
        library.ultra26_input_gradient_f32(adjoint, gradient, signs, strengths, shape, threads=6)
        self.assertTrue(torch.equal(adjoint, gradient @ weights))

    def test_independent_embedding_contacts_remain_additive_in_exact_integer_activity(self):
        library = L.OptionalProjectionLibrary("cpu")
        signs = packed([[0, 2, 1]], 2, 0x55)
        strengths = packed([[0, 25, 8]], 5)
        output = torch.empty((1, 3, 2), dtype=torch.int32)
        library.ultra_device_embedding_base(output, signs, strengths, control([3, 1, 0]), threads=3)
        library.ultra_device_embedding_repeat(output, control([0, 0, 0, 0]),
            packed([[2, 0]], 2, 0x55), packed([[25, 0]], 5), control([3, 1, 2]), torch.zeros(1, dtype=torch.int32), threads=3)
        self.assertEqual(output.view(torch.int64).reshape(-1).tolist(), [24, 26, 0])
        store = torch.zeros((2, 5))
        error = torch.zeros(1, dtype=torch.int32)
        library.ultra_device_integer_store_f32(store, output, control([3, 2, 0, 5, 1, 1, 1]), torch.tensor([.5]), error, threads=6)
        self.assertEqual(store.tolist(), [[0., 12., 13., 0., 0.], [0., 12., 13., 0., 0.]])
        self.assertEqual(error.item(), 0)

    def test_gather_scatter_derivative_and_finite_status_use_original_consumer_geometry(self):
        library = L.OptionalProjectionLibrary("cpu")
        source = torch.arange(12, dtype=torch.float32)
        output = torch.empty((2, 3)); error = torch.zeros(1, dtype=torch.int32)
        library.ultra_device_gather_f32(output, source, control([1, 5]), control([3, 2, 2]), error, threads=6)
        self.assertEqual(output.tolist(), [[1., 3., 5.], [5., 7., 9.]])
        gradient = torch.tensor([[.5, -.25], [1., .125]])
        derivative = torch.zeros((2, 3))
        library.ultra_device_gradient(derivative, output, gradient, control([3, 2, 2]), error, threads=6)
        self.assertTrue(torch.equal(derivative, gradient.T @ output))
        target = torch.zeros((2, 6))
        library.ultra_device_store_f32(target, output, control([3, 2, 0, 6, 2, 1, 0]), torch.tensor([.25]), error, threads=6)
        self.assertTrue(torch.equal(target[:, 2:5], output * .25))
        self.assertEqual(error.item(), 0)

    def test_control_metadata_is_not_obtained_by_copying_device_parameter_or_activity_to_cpu(self):
        library = L.OptionalProjectionLibrary("cpu")
        with self.assertRaisesRegex(ValueError, "caller-owned"):
            library.ultra_device_gather_f32(torch.empty(1, 1), torch.ones(1), control([0]),
                torch.tensor([1, 1, 1], dtype=torch.int32), torch.zeros(1, dtype=torch.int32), threads=1)


if __name__ == "__main__": unittest.main()
