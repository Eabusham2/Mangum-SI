"""Real tiny GPU host Tensor bytes/Store; no neural or brain constructor."""
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_device_resources as F

A = importlib.import_module(F.PACKAGE + ".ultra_host_activity_state")
D = importlib.import_module(F.PACKAGE + ".ultra_device_activity")
STORE = importlib.import_module(F.PACKAGE + ".ultra_state_store")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DeviceHostCases(unittest.TestCase):
    def setUp(self):
        F.DeviceStorageCases.setUp(self)
        self.directory = self.directory.resolve()
    cleanup = F.DeviceStorageCases.cleanup
    main_grant = F.DeviceStorageCases.main_grant

    def fixture(self):
        resources = self.binding.hooks()
        def gpu(value):
            return self.controller.from_cpu(value, device="mps", purpose="tiny actual host-state source")
        liquid = gpu(torch.tensor([[.25, -0., 1.5]]))
        working = gpu(torch.tensor([.5, -.5, 2.]))
        afterimage = gpu(torch.tensor([1., -0., 3.]))
        lifecycle = A.OrganicMemoryLifecycle(afterimage_vectors=[afterimage], afterimage_items=[{"id": "actual-host-episode"}])
        brain = SimpleNamespace(liquid_state=liquid, working_memory=[working], workspace_items=[{"id": "actual-working"}],
            memory_lifecycle=lifecycle, _optimizer=A.PackedOnlyOptimizer(), _optimizer_offloaded=False,
            _optimizer_scratch_pointer=None, slow_anchors={}, slow_importance={},
            _starter_action_language_cache=liquid, _starter_action_internal_cache=None,
            _starter_action_target_cache=torch.tensor([7], dtype=torch.int64))
        growth, constructor = torch.Generator(device="cpu"), torch.Generator(device="cpu")
        growth.manual_seed(11); constructor.manual_seed(19)
        host = SimpleNamespace(result=SimpleNamespace(registry_domain=SimpleNamespace(generator=growth)),
            backend=SimpleNamespace(committed_counter=3, private_rng_state=constructor.get_state))
        return resources, brain, host

    def test_actual_gpu_host_roundtrip_and_final_validation_need_no_resource_callbacks(self):
        self.main_grant()
        with D.UltraDeviceActivity(self.controller):
            resources, brain, host = self.fixture()
            store = STORE.UltraStateStore(self.directory / "actual-gpu-host", "tiny-host", chunk_bytes=4096,
                reserve=self.policy.reserve_ram)
            self.addCleanup(store.close)
            with A.host_activity_boundary(brain, host, resources=resources, chunk_bytes=4096) as boundary:
                record = boundary.capture()
                with boundary.validation_window():
                    with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("resource callback in final validation")):
                        boundary.validate()
                    pointer = store.save(record, 0, validate_source=boundary.validate)
            with self.assertRaises(A.UltraHostActivityError):
                boundary.validate()
        saved = store.load(pointer, lazy=True)
        staged, growth, constructor, counter, lease = A.stage_activity(saved, resources=resources)
        try:
            self.assertEqual(counter, 3)
            self.assertEqual(staged["liquid_state"].device.type, "cpu")
            torch.testing.assert_close(staged["liquid_state"], brain.liquid_state.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(staged["working_memory"][0], brain.working_memory[0].cpu(), rtol=0, atol=0)
            torch.testing.assert_close(staged["memory_lifecycle"].afterimage_vectors[0], brain.memory_lifecycle.afterimage_vectors[0].cpu(), rtol=0, atol=0)
            self.assertTrue(torch.equal(growth.get_state(), host.result.registry_domain.generator.get_state()))
            self.assertTrue(torch.equal(constructor, host.backend.private_rng_state()))
        finally:
            lease.release()

    def test_first_gpu_host_admission_cannot_mutate_another_source(self):
        self.main_grant()
        with D.UltraDeviceActivity(self.controller):
            resources, brain, host = self.fixture()
            original = self.policy.reserve_ram
            def reserve(size, purpose):
                if purpose == "Ultra frozen addressed GPU tensor-source metadata":
                    brain.working_memory[0].data.add_(1)
                return original(size, purpose)
            with patch.object(self.policy, "reserve_ram", reserve), self.assertRaisesRegex(RuntimeError, "frozen Ultra device source"):
                with A.host_activity_boundary(brain, host, resources=resources, chunk_bytes=4096):
                    self.fail("changed live GPU host source reached capture")
            self.assertFalse(self.controller.storage_frozen(brain.working_memory[0]))
            self.assertNotIn(A._FENCE, brain.__dict__)


if __name__ == "__main__":
    unittest.main()
