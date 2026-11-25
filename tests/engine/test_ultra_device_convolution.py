"""Tiny actual MPS convolution/adjoint/credit cases, never a brain instance."""
from __future__ import annotations

from contextlib import closing
import gc
import importlib
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import test_ultra_torch_ops as F

H = importlib.import_module(F.PACKAGE + ".ultra_host_resources")
O = importlib.import_module(F.PACKAGE + ".offload")
L = importlib.import_module(F.PACKAGE + ".shared_resource_ledger")
DC = importlib.import_module(F.PACKAGE + ".ultra_device_convolution")
ACTIVITY = importlib.import_module(F.PACKAGE + ".ultra_device_activity")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS device unavailable")
class DeviceConvolutionCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-device-convolution-")
        self.root = Path(self.temp.name)
        self.environment = patch.dict(os.environ, {}, clear=True); self.environment.start()
        self.ledger = L.SharedResourceLedger(self.root / "ledger.sqlite")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation",
            shared_resource_owner_id="device-convolution", shared_ledger=self.ledger,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                "autoIncreaseStorage": False, "storageDirectories": []})
        self.binding = H.UltraHostResources(self.policy)
        self.allocator = self.binding.device_allocator()
        self.addCleanup(self.cleanup)
        status = self.policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("actual host memory cannot admit this tiny MPS fixture")
        budget = status["systemRamBudgetBytes"]
        self.ledger.register_owner("device-convolution", 0, budget)
        with self.ledger._transaction() as db:
            db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER NOT NULL,maximum INTEGER NOT NULL,minimum INTEGER NOT NULL,demand INTEGER NOT NULL,mode TEXT NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL)")
            db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", (
                "device-convolution", budget, budget, 0, 1, "manual", 1, os.getpid(), "main-convolution-fixture"))
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", (
                "device-convolution", "mps:0", "mps", "ram:system", min(budget, 256 * 1024 * 1024),
                1, 1, os.getpid(), "main-convolution-fixture", "b" * 64))

    def cleanup(self):
        gc.collect(); torch.mps.synchronize()
        self.allocator.retry_cleanup(); self.binding.close()
        self.environment.stop(); self.temp.cleanup()

    def device(self, values, purpose="tiny actual convolution fixture input"):
        return self.allocator.from_cpu(values.detach().contiguous(), device="mps", purpose=purpose)

    def test_padding_gather_and_duplicate_scatter_run_on_actual_mps(self):
        module = F.make_conv(1, channels=(1, 1), kernel=2, padding=1, resources=self.binding.hooks()).eval()
        self.addCleanup(module.owner.close)
        values = self.device(torch.tensor([[[2., 3.]]]))
        geometry = module._geometry(values)
        records = module._records(0, 3, geometry[1])
        tile = DC._gather(module, values, records, 0, 0, 2, geometry, self.allocator, outgoing=False)
        self.assertEqual(tile.device.type, "mps")
        self.assertEqual(tile.cpu().tolist(), [[0., 2.], [2., 3.], [3., 0.]])
        target = self.allocator.empty(tuple(values.shape), dtype=values.dtype, device="mps", purpose="tiny scatter target", zero=True)
        DC._scatter(module, target, tile, records, 0, 0, 2, geometry, self.allocator, outgoing=False)
        self.assertEqual(target.cpu().tolist(), [[[4., 6.]]])

    def test_wide_gather_and_scatter_keep_exact_coordinates_inside_device_activity(self):
        runtime = importlib.import_module(F.PACKAGE + ".jsonl_span_runtime")
        if not DC._COORD_LEGACY or not runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 CPU-staging runtime")
        module = F.make_conv(2, channels=(8, 4), kernel=3, stride=2, padding=1, resources=self.binding.hooks()).eval()
        self.addCleanup(module.owner.close)
        cpu = (torch.arange(8 * 12 * 12, dtype=torch.float32).remainder(7) - 3).reshape(1, 8, 12, 12)
        cpu[0, 0, 0, 0] = -0.
        values = self.device(cpu)
        geometry = module._geometry(values)
        records = module._records(0, 32, geometry[1])
        width = 8 * 9
        axes, mask = DC._coordinates(module, records, 0, 0, width, geometry, outgoing=False)
        self.assertGreater(sum(map(len, axes)), ACTIVITY._MAX_LEAVES)
        self.assertTrue(any(mask) and not all(mask))
        coordinate = torch.tensor(axes, dtype=torch.int64)
        expected = cpu[tuple(coordinate)].reshape(32, width) * torch.tensor(mask, dtype=cpu.dtype).reshape(32, width)
        valid = torch.tensor([index for index, keep in enumerate(mask) if keep], dtype=torch.int64)
        expected_scatter = torch.zeros_like(cpu)
        expected_scatter.index_put_(tuple(coordinate[:, valid]), expected.reshape(-1)[valid], accumulate=True)
        with patch.object(self.policy, "execution_device", "mps"), ACTIVITY.UltraDeviceActivity(self.allocator), \
                module.owner._mutation("wide-device-coordinate-fixture") as capability:
            lease = module._tile_lease(4, width, 32)
            try:
                gathered = DC._gather(module, values, records, 0, 0, width, geometry, self.allocator,
                    outgoing=False, bounded=True)
                target = self.allocator.empty(cpu.shape, dtype=cpu.dtype, device=values.device,
                    purpose="wide convolution scatter fixture output", zero=True)
                DC._scatter(module, target, gathered, records, 0, 0, width, geometry, self.allocator,
                    outgoing=False, bounded=True)
                self.assertTrue(torch.equal(gathered.cpu().view(torch.int32), expected.view(torch.int32)))
                self.assertTrue(torch.equal(target.cpu(), expected_scatter))
            finally:
                module.owner._release_lease(lease, capability=capability)
        del gathered, target, values

    def test_wide_input_adjoint_uses_owned_mps_without_updating_weights(self):
        runtime = importlib.import_module(F.PACKAGE + ".jsonl_span_runtime")
        if not DC._COORD_LEGACY or not runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 CPU-staging runtime")
        module = F.make_conv(2, channels=(8, 4), kernel=3, stride=2, padding=1, resources=self.binding.hooks()).eval()
        self.addCleanup(module.owner.close)
        cpu = (torch.arange(8 * 12 * 12, dtype=torch.float32).remainder(7) - 3).reshape(1, 8, 12, 12)
        tape = cpu.double().requires_grad_(True)
        expected_output, _, _ = F.oracle(module, tape)
        gradient = (torch.arange(expected_output.numel(), dtype=torch.float32).remainder(5) - 2).reshape(expected_output.shape)
        (expected_adjoint,) = torch.autograd.grad(expected_output, tape, gradient.double())
        values, signal = self.device(cpu), self.device(gradient, "wide adjoint fixture signal")
        before = module.owner.generation_signature()
        with torch.no_grad(), patch.object(self.policy, "execution_device", "mps"), ACTIVITY.UltraDeviceActivity(self.allocator):
            with closing(module.owner.capture_projection()) as snapshot:
                actual = module._input_gradient(values, signal, snapshot, module._geometry(values))
                self.assertEqual(actual.device.type, "mps")
                self.assertTrue(torch.equal(actual.cpu().view(torch.int32), expected_adjoint.float().view(torch.int32)))
        self.assertEqual(module.owner.generation_signature(), before)
        del actual, values, signal

    def test_wide_bias_derivatives_use_owned_mps_before_any_weight_update(self):
        runtime = importlib.import_module(F.PACKAGE + ".jsonl_span_runtime")
        if not DC._COORD_LEGACY or not runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified arm64 CPU-staging runtime")
        module = F.make_conv(2, channels=(4, 64), kernel=3, stride=2, padding=1, resources=self.binding.hooks()).eval()
        self.addCleanup(module.owner.close)
        cpu = (torch.arange(4 * 12 * 12, dtype=torch.float32).remainder(5) - 2).reshape(1, 4, 12, 12)
        gradient = (torch.arange(64 * 6 * 6, dtype=torch.float32).remainder(7) - 3).reshape(1, 64, 6, 6)
        self.assertGreater(4 * 32 * 64, ACTIVITY._MAX_LEAVES)
        before = module.owner.generation_signature()

        def collect(_snapshot, tiles, *, bias_tiles, capability):
            module.owner._require_capability(capability)
            # Consume the real inherited derivative producers, but never
            # enter the weight/eligibility transaction.
            return tuple(tuple((row, column, tensor.detach().cpu().clone()) for row, column, tensor in stream)
                for stream in (tiles, bias_tiles))

        with torch.no_grad(), patch.object(module.owner, "_learn_tiles_in_phase", collect):
            expected = module.learn_from_gradient(cpu, gradient)
            values, signal = self.device(cpu), self.device(gradient, "wide derivative fixture signal")
            with patch.object(self.policy, "execution_device", "mps"), ACTIVITY.UltraDeviceActivity(self.allocator):
                actual = module.learn_from_gradient(values, signal)
        for result, reference in zip(actual, expected, strict=True):
            for (row, column, value), (old_row, old_column, old_value) in zip(result, reference, strict=True):
                self.assertEqual((row, column, value.dtype, value.shape), (old_row, old_column, old_value.dtype, old_value.shape))
                self.assertTrue(torch.equal(value.view(torch.int64), old_value.view(torch.int64)))
        self.assertTrue(actual[1])
        self.assertEqual(module.owner.generation_signature(), before)
        del values, signal

    def test_all_six_actual_device_forwards_and_input_adjoints_use_no_cpu_executor(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                with self.subTest(dimensions=dimensions, transposed=transposed):
                    module = F.make_conv(dimensions, transposed, channels=(1, 1), kernel=2,
                        resources=self.binding.hooks()).eval()
                    shape = (1, 1, *((2,) * dimensions))
                    cpu = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape).div(7)
                    reference = cpu.double().requires_grad_(True)
                    expected, _, _ = F.oracle(module, reference)
                    values = self.device(cpu).requires_grad_(True)
                    with patch.object(module.owner.executor, "forward", side_effect=AssertionError("CPU projection called")), \
                            patch.object(module.owner.executor, "input_gradient", side_effect=AssertionError("CPU input adjoint called")):
                        actual = module(values)
                        downstream = self.device(torch.ones(tuple(actual.shape), dtype=torch.float32), "tiny actual MPS downstream")
                        # Request an explicit vector-Jacobian product; this is
                        # an actual MPS operator graph, not a model trainer.
                        (adjoint,) = torch.autograd.grad(actual, values, downstream)
                    expected.sum().backward()
                    self.assertEqual(actual.device.type, "mps")
                    self.assertEqual(adjoint.device.type, "mps")
                    self.assertTrue(torch.allclose(actual.cpu().double(), expected.detach(), atol=2e-5, rtol=2e-5))
                    self.assertTrue(torch.allclose(adjoint.cpu().double(), reference.grad, atol=2e-5, rtol=2e-5))
                    del actual, adjoint, values, downstream
                    gc.collect(); module.owner.close()

    def test_actual_mps_derivative_tiles_teach_all_six_native_owners(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                with self.subTest(dimensions=dimensions, transposed=transposed):
                    module = F.make_conv(dimensions, transposed, channels=(1, 1), kernel=1, zero=True,
                        scale=1, resources=self.binding.hooks())
                    values = self.device(torch.ones((1, 1, *((2,) * dimensions)), dtype=torch.float32))
                    output = module(values)
                    gradient = self.device(torch.full(tuple(output.shape), -2. / output.numel(), dtype=torch.float32),
                        "tiny actual MPS derivative signal")
                    with patch.object(module, "_input_tile", side_effect=AssertionError("CPU gather called")), \
                            patch.object(module, "_output_gradient_tile", side_effect=AssertionError("CPU derivative gather called")):
                        output.backward(gradient)
                    self.assertEqual(module.owner.matrix.contact(0, 0).weight, 2)
                    self.assertEqual(module.owner.bias_matrix.contact(0, 0).weight, 2)
                    self.assertEqual(module.owner.revision, 1)
                    del output, gradient, values
                    gc.collect(); module.owner.close()

    def test_half_activity_derivatives_accumulate_on_mps_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                module = F.make_conv(1, channels=(1, 1), kernel=1, zero=True, scale=1,
                    resources=self.binding.hooks())
                values = self.device(torch.ones((1, 1, 8), dtype=dtype))
                output = module(values)
                gradient = self.device(torch.full(tuple(output.shape), -.25, dtype=dtype))
                original = self.allocator.empty
                observed = []
                def empty(shape, **options):
                    if options["purpose"] in {"Ultra device convolution derivative tile", "Ultra device convolution bias derivative"}:
                        observed.append(options["dtype"])
                    return original(shape, **options)
                with patch.object(self.allocator, "empty", empty): output.backward(gradient)
                self.assertEqual(observed, [torch.float32, torch.float32])
                self.assertEqual(module.owner.matrix.contact(0, 0).weight, 2)
                self.assertEqual(module.owner.bias_matrix.contact(0, 0).weight, 2)
                del output, gradient, values
                gc.collect(); module.owner.close()


if __name__ == "__main__": unittest.main()
