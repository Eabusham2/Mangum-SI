"""Exact tiny host activity; no brain/model construction or training."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


PACKAGE = "_omni_ultra_complete_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
A = importlib.import_module(PACKAGE + ".ultra_host_activity_state")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
R = importlib.import_module(PACKAGE + ".ultra_temporal")


class Lease:
    def __init__(self, ledger, size): self.ledger, self.size, self.active = ledger, size, True
    def release(self):
        if self.active:
            self.ledger.held -= self.size; self.active = False
    def __enter__(self): return self
    def __exit__(self, *_): self.release()


class Ledger:
    def __init__(self): self.held, self.callback = 0, None
    def reserve(self, size, label):
        if self.callback is not None: self.callback(size, label)
        self.held += size
        return Lease(self, size)


class ActivityCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-ultra-host-activity-")
        self.addCleanup(self.directory.cleanup)
        self.ledger = Ledger()
        self.resources = R.ResourceHooks(self.ledger.reserve)
        self.store = S.UltraStateStore(Path(self.directory.name).resolve() / "host", "fixture-owner",
            metadata_budget_bytes=65536, payload_budget_bytes=10**7, chunk_bytes=4096,
            reserve=self.ledger.reserve)
        self.addCleanup(self.store.close)

    def fixture(self):
        lifecycle = A.OrganicMemoryLifecycle(cycle=5,
            afterimage_vectors=[torch.tensor([0.25, -0.0, 2.5])],
            afterimage_items=[{"id": "original-episode", "source": "user", "custom": ["keep", 7]}],
            active_focus=[{"assemblyId": "same-real-assembly", "strength": .8}],
            settled_experiences=3, last_source="keep source exactly")
        brain = types.SimpleNamespace(lifecycle=0, memory_lifecycle=lifecycle,
            liquid_state=torch.tensor([[0.0, -0.0, 1.25]]),
            working_memory=[torch.tensor([1., 2., 3.]), torch.tensor([4., 5., 6.])],
            workspace_items=[{"id": "working-a", "custom": 1}, {"id": "working-b", "custom": 2}],
            _optimizer=A.PackedOnlyOptimizer(), _optimizer_offloaded=False, _optimizer_scratch_pointer=None,
            slow_anchors={}, slow_importance={},
            _starter_action_language_cache=torch.tensor([[.1, .2]]),
            _starter_action_internal_cache=None, _starter_action_target_cache=torch.tensor([7], dtype=torch.int64))
        growth, constructor = torch.Generator(device="cpu"), torch.Generator(device="cpu")
        growth.manual_seed(11); constructor.manual_seed(19)
        backend = types.SimpleNamespace(committed_counter=9, private_rng_state=lambda: constructor.get_state().clone())
        host = types.SimpleNamespace(result=types.SimpleNamespace(registry_domain=types.SimpleNamespace(generator=growth)), backend=backend)
        return brain, host

    def test_streamed_roundtrip_preserves_all_bits_order_and_private_rng_without_global_rng(self):
        brain, host = self.fixture()
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG mutation")), \
                patch.object(torch, "stack", side_effect=AssertionError("history stack")):
            with A.host_activity_boundary(brain, host, resources=self.resources, chunk_bytes=4096) as boundary:
                pointer = self.store.save(boundary.capture(), 7, validate_source=boundary.validate)
            state = self.store.load(pointer, lazy=True)
            values, growth, constructor, counter, lease = A.stage_activity(state, resources=self.resources)
            self.addCleanup(lease.release)
        self.assertEqual(counter, 9)
        self.assertEqual(values["workspace_items"], brain.workspace_items)
        self.assertEqual(values["memory_lifecycle"].afterimage_items, brain.memory_lifecycle.afterimage_items)
        self.assertTrue(torch.equal(values["liquid_state"].view(torch.uint8), brain.liquid_state.view(torch.uint8)))
        self.assertTrue(torch.equal(values["working_memory"][1], brain.working_memory[1]))
        self.assertTrue(torch.equal(values["memory_lifecycle"].afterimage_vectors[0], brain.memory_lifecycle.afterimage_vectors[0]))
        self.assertTrue(torch.equal(growth.get_state(), host.result.registry_domain.generator.get_state()))
        self.assertTrue(torch.equal(constructor, host.backend.private_rng_state()))
        lease.release()
        self.assertEqual(self.ledger.held, 0)

    def test_final_cas_rejects_raw_host_tensor_or_metadata_mutation(self):
        for mutation in (lambda b: b.liquid_state.fill_(7),
                lambda b: b.workspace_items[0].update(custom=99),
                lambda b: b.memory_lifecycle.afterimage_items[0].update(custom="replaced")):
            with self.subTest(mutation=mutation):
                brain, host = self.fixture()
                with A.host_activity_boundary(brain, host, resources=self.resources, chunk_bytes=4096) as boundary:
                    state = boundary.capture()
                    mutation(brain)
                    with self.assertRaises(A.UltraHostActivityError): self.store.save(state, 0, validate_source=boundary.validate)

    def test_fence_precedes_resource_callback_and_expired_capability_cannot_validate(self):
        brain, host = self.fixture()
        calls = []
        def callback(_size, _label):
            calls.append(True)
            with self.assertRaises(RuntimeError):
                with A.host_activity_boundary(brain, host, resources=self.resources): pass
        self.ledger.callback = callback
        with A.host_activity_boundary(brain, host, resources=self.resources, chunk_bytes=4096) as boundary:
            boundary.validate()
        with self.assertRaises(A.UltraHostActivityError): boundary.validate()
        self.assertTrue(calls)
        self.assertNotIn(A._FENCE, brain.__dict__)

    def test_alignment_and_unmapped_optimizer_state_are_refused_without_loss(self):
        brain, host = self.fixture()
        brain.working_memory.append(torch.ones(3))
        with self.assertRaises(A.UltraHostActivityError):
            with A.host_activity_boundary(brain, host, resources=self.resources): pass
        self.assertEqual(len(brain.working_memory), 3)
        brain.working_memory.pop()
        brain.slow_anchors["float master"] = torch.ones(3)
        with self.assertRaises(A.UltraHostActivityError):
            with A.host_activity_boundary(brain, host, resources=self.resources): pass
        self.assertEqual(self.ledger.held, 0)

    def test_private_growth_and_constructor_rng_changes_are_guarded(self):
        brain, host = self.fixture()
        with A.host_activity_boundary(brain, host, resources=self.resources, chunk_bytes=4096) as boundary:
            torch.randint(0, 10, (1,), generator=host.result.registry_domain.generator)
            with self.assertRaises(A.UltraHostActivityError): boundary.validate()

    def test_malformed_or_nonfinite_stored_activity_does_not_publish_candidates(self):
        brain, host = self.fixture()
        with A.host_activity_boundary(brain, host, resources=self.resources, chunk_bytes=4096) as boundary:
            pointer = self.store.save(boundary.capture(), 0)
        state = self.store.load(pointer, lazy=True)
        state["workspaceItems"] = state["workspaceItems"][:1]
        with self.assertRaises(A.UltraHostActivityError): A.stage_activity(state, resources=self.resources)
        self.assertEqual(self.ledger.held, 0)
        self.assertEqual(len(brain.working_memory), 2)

    def test_release_failure_retains_lease_but_removes_expired_host_fence(self):
        brain, host = self.fixture()
        ledger = self.ledger
        class Refusal(Lease):
            refused = False
            def release(self):
                if not self.refused:
                    self.refused = True
                    raise OSError("fixture release acknowledgement lost")
                super().release()
        def reserve(size, _label):
            ledger.held += size
            return Refusal(ledger, size)
        hooks = R.ResourceHooks(reserve)
        with self.assertRaisesRegex(OSError, "acknowledgement") as error:
            with A.host_activity_boundary(brain, host, resources=hooks): pass
        self.assertNotIn(A._FENCE, brain.__dict__)
        self.assertGreater(self.ledger.held, 0)
        error.exception.retirement_owner.release()
        self.assertEqual(self.ledger.held, 0)


if __name__ == "__main__": unittest.main()
