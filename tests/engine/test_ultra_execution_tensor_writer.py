"""Actual MPS byte-only suspension files; no brain/model construction."""
import importlib
import gc
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_native_device as F
from .test_ultra_device_resources import PACKAGE

A = importlib.import_module(PACKAGE + ".ultra_device_activity")
READ = importlib.import_module(PACKAGE + ".ultra_device_tensor_state")
W = importlib.import_module(PACKAGE + ".ultra_execution_tensor_writer")
H = importlib.import_module(PACKAGE + ".ultra_host_resources")
IO = importlib.import_module(PACKAGE + ".bounded_tensor_io")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class GPUExecutionWriterCases(unittest.TestCase):
    setUp = F.NativeDeviceCases.setUp
    cleanup = F.NativeDeviceCases.cleanup
    main_grant = F.NativeDeviceCases.main_grant

    def source(self):
        binding = H.UltraHostResources(self.policy)
        def close_binding():
            # The cancellation path can finish before the real queued GPU
            # byte gather retires its last native storage view.
            gc.collect(); torch.mps.synchronize()
            binding.device_allocator().retry_cleanup()
            binding.close()
        self.addCleanup(close_binding)
        resources, allocator = binding.hooks(), binding.device_allocator()
        lease = resources.acquire(600000, "tiny fixture original and decoded canonical bytes")
        self.addCleanup(lease.release)
        cpu = torch.arange(50000, dtype=torch.float32)
        value = allocator.from_cpu(cpu, device="mps", purpose="200KiB actual execution source")
        directory = self.directory / "pending-gpu-files"; directory.mkdir()
        return resources, allocator, cpu, value, directory

    def test_more_than64k_actual_gpu_bytes_use_only_prepared_canonical_sources_in_a_new_app_slice(self):
        self.main_grant(); resources, allocator, cpu, value, directory = self.source()
        family = READ.UltraDeviceTensorFamily(resources, ((("cursor", "cache"), value),))
        with A.UltraDeviceActivity(allocator): family.__enter__()
        try:
            with A.UltraDeviceActivity(allocator), patch.object(torch.Tensor, "cpu", side_effect=AssertionError("no Tensor.cpu snapshot fallback")):
                writer = W.UltraExecutionStateWriter(directory, policy=self.policy, resources=resources, family=family)
                record = writer.tensor(value)
                self.assertEqual(writer.tensor(value), record)
                self.assertEqual(len(writer.files), 1)
                writer.close()
            reader = IO.BoundedTensorFile(directory / record["file"], chunk_bytes=65536)
            torch.testing.assert_close(reader.tensor("activity"), cpu, rtol=0, atol=0)
            self.assertGreater(writer.files[record["file"]]["bytes"], 65536)
        finally: family.retry_cleanup()

    def test_cancelled_gpu_file_stays_inert_evidence_and_foreign_tensor_never_starts_file(self):
        self.main_grant(); resources, allocator, cpu, value, directory = self.source()
        with A.UltraDeviceActivity(allocator), READ.UltraDeviceTensorFamily(resources,
                ((("cursor", "cache"), value),)) as family:
            outsider = allocator.from_cpu(torch.ones(2), device="mps", purpose="unlisted execution tensor")
            writer = W.UltraExecutionStateWriter(directory, policy=self.policy, resources=resources, family=family)
            with self.assertRaisesRegex(ValueError, "outside its typed"):
                writer.tensor(outsider)
            self.assertEqual(list(directory.iterdir()), [])
            calls = []
            def cancel(): calls.append(True); return len(calls) >= 3
            writer = W.UltraExecutionStateWriter(directory, policy=self.policy, resources=resources, family=family, cancelled=cancel)
            with self.assertRaisesRegex(InterruptedError, "snapshot paused"):
                writer.tensor(value)
            writer.retry_cleanup()
            self.assertFalse(writer.files)
            failed = list(directory.glob("*.tmp"))
            self.assertEqual(len(failed), 1)
            self.assertGreater(failed[0].stat().st_size, 65536)
            self.assertFalse((directory / "t-0.safetensors").exists())
            with self.assertRaisesRegex(RuntimeError, "failed"):
                writer.tensor(value)


if __name__ == "__main__": unittest.main()
