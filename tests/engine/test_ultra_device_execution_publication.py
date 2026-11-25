"""Real tiny native GPU publication sources, no whole brain/decoder ctor."""
import hashlib
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_device_working_state as F
from .test_ultra_device_resources import PACKAGE

A = importlib.import_module(PACKAGE + ".ultra_device_activity")
U = importlib.import_module(PACKAGE + ".ultra_execution_checkpoint")
G = importlib.import_module(PACKAGE + ".generation_cursor")
E = importlib.import_module(PACKAGE + ".execution_checkpoint")
CLOCK = importlib.import_module(PACKAGE + ".activity_clock")
IO = importlib.import_module(PACKAGE + ".bounded_tensor_io")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DevicePublicationCases(unittest.TestCase):
    setUp = F.DeviceWorkingCases.setUp
    cleanup = F.DeviceWorkingCases.cleanup
    main_grant = F.DeviceWorkingCases.main_grant
    host = F.DeviceWorkingCases.host
    accepted = F.DeviceWorkingCases.accepted

    def test_actual_cortical_cursor_publication_streams_sources_and_validates_in_fresh_app_slice(self):
        self.main_grant(); host, adapter, owner, cortical = self.accepted(declared_native_only=True)
        clock = CLOCK.ActivityClock(paused=True)
        brain = SimpleNamespace(brain_id="pending-gpu-fixture", decoder=host.result.module.decoder,
            device=torch.device("mps:0"), resource_policy=self.policy, _ultra_native_host=host,
            _owned_activity_clock=lambda: clock)
        with adapter.activity():
            generated = adapter.allocator.from_cpu(torch.tensor([[1, 4]], dtype=torch.long), device="mps", purpose="actual paused token frontier")
            cursor = G.NativeGenerationCursor(generated, 1, None, None, [0.], host.backend.private_rng_state(),
                None, 2, 2, 4, {"context_capacity": 8}, {"last_generation_neural_state": cortical._receipt[2]})
            cursor.ultra_activity = owner.activity.fork()
        self.addCleanup(cursor.close)
        context = {"turn_id": "pending-turn", "input_sha256": hashlib.sha256(b"inert").hexdigest(),
            "clean": "inert", "before_parameters": object()}
        store = E.ExecutionCheckpointStore(self.directory, brain.brain_id, policy=self.policy)
        publication = U.UltraExecutionPublication(store, brain, context, cursor, phase="native",
            worker_state={"turnId": "pending-turn"}, journal=None, continuation=None)
        try:
            leaves = U.execution_tensor_leaves(publication)
            self.assertTrue(any(tensor is generated for _path, tensor in leaves))
            self.assertTrue(any("activity" in path for path, _tensor in leaves))
            self.assertIsNone(A.current_device_activity())
            self.assertTrue(publication.files)
            record = publication.payload["entries"]
            encoded_cursor = next(value for key, value in record if key == "cursor")
            self.assertEqual(encoded_cursor["kind"], "ultra-generation-v1")
            with adapter.activity(), publication.read_scope(): publication.validate()
            with adapter.activity():
                # Prepare every candidate before starting the owner-held
                # final window; no fresh allocation belongs inside that CAS.
                replacement = adapter.allocator.from_cpu(torch.tensor([[1, 4]], dtype=torch.long), device="mps", purpose="foreign replacement frontier")
                with publication.validation_window():
                    with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("new callback at pending final CAS")), \
                            patch.object(adapter.allocator, "_allocate", side_effect=AssertionError("new GPU allocation at pending final CAS")):
                        publication.validate()
                    with self.assertRaisesRegex(RuntimeError, "active publication"):
                        publication.close_sources()
                    # Ownership/geometry replacement is rejected even if bytes match.
                    cursor.generated = replacement
                    with self.assertRaisesRegex(RuntimeError, "closure changed"):
                        publication.validate()
                    cursor.generated = generated
                    publication.validate()
            self.assertTrue(all((publication.directory / name).is_file() for name in publication.files))
        finally:
            publication.active = False
            publication.close_sources()
        self.assertIsNone(publication.cursor)
        self.assertIs(cursor.generated, generated)
        self.assertFalse(adapter.allocator.storage_frozen(generated))


if __name__ == "__main__": unittest.main()
