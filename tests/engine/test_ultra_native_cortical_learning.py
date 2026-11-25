"""Actual native packed-step dispatch joins tiny cortical and ordinary owners."""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import UltraTorchCortexTests as _Fixture, PACKAGE, torch, U, C, X, T


N = importlib.import_module(PACKAGE + ".model")
G = importlib.import_module(PACKAGE + ".ultra_native_cortical_learning")


def _root(case, count=1):
    root = torch.nn.Module()
    regions = [case.region("joint:cortex:" + str(index), width=1) for index in range(count)]
    root.cortices = torch.nn.ModuleList(regions)
    extra = U.UltraTorchMatrixOwner("joint:ordinary-head", C.UltraConnectionMatrix.from_values(1, 1, [1]),
        learning_rate=1, resources=case.ledger.hooks())
    case.owners.append(extra)
    root.head = U.UltraPackedLinear(extra)
    root.__dict__[X.OWNER_REGISTRY] = tuple(owner for region in regions for owner in region.projection_owners) + (extra,)
    root.__dict__[X.CORTICAL_REGISTRY] = tuple(region.control_owner for region in regions)
    return root, regions, extra


def _run(case, root, regions):
    source = torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64)
    hidden = root.head(source)
    losses = []
    for region in regions:
        learning = G.current_cortical_learning(region)
        result = case.sequence(region, hidden, learning=learning)
        losses.append(result.output.sum())
    sum(losses).backward()


class UltraNativeCorticalLearningTests(unittest.TestCase):
    setUp = _Fixture.setUp
    cleanup = _Fixture.cleanup
    region = _Fixture.region
    sequence = _Fixture.sequence

    def test_actual_model_packed_step_joins_every_projection_and_cortical_control(self):
        root, regions, extra = _root(self)
        with N.packed_online_step((root,), max_scratch_synapses=100):
            _run(self, root, regions)
            self.assertEqual(extra.revision, 0)
            self.assertEqual(regions[0].control_owner.revision, 0)
        self.assertEqual(extra.revision, 1)
        self.assertEqual(regions[0].control_owner.revision, 1)
        self.assertTrue(all(owner.revision == 1 for owner in regions[0].projection_owners))


    def test_late_second_control_prepare_refusal_rolls_back_all_model_owners(self):
        root, regions, extra = _root(self, 2)
        before = tuple(region.control_owner.get_extra_state() for region in regions)
        original = X.CorticalLearningWave._prepare_controls
        calls = []
        def failing(wave):
            calls.append(wave.region.owner_id)
            if len(calls) == 2:
                raise MemoryError("second actual cortical candidate refused")
            return original(wave)
        with patch.object(X.CorticalLearningWave, "_prepare_controls", failing):
            with self.assertRaisesRegex(MemoryError, "second actual"):
                with N.packed_online_step((root,), max_scratch_synapses=100):
                    _run(self, root, regions)
        self.assertEqual(tuple(region.control_owner.get_extra_state() for region in regions), before)
        self.assertEqual(extra.revision, 0)
        self.assertTrue(all(owner.revision == 0 for region in regions for owner in region.projection_owners))
        self.assertTrue(all(region._active_wave is None for region in regions))


    def test_standalone_control_finish_cannot_escape_global_coordinator(self):
        root, regions, extra = _root(self)
        with N.packed_online_step((root,), max_scratch_synapses=100):
            learning = G.current_cortical_learning(regions[0])
            with self.assertRaisesRegex(RuntimeError, "all-model"):
                learning.commit()
            with self.assertRaisesRegex(RuntimeError, "all-model"):
                learning.discard()
            with self.assertRaises(RuntimeError):
                regions[0].learning_wave().begin()
            _run(self, root, regions)
        self.assertEqual(extra.revision, 1)


    def test_missing_or_malformed_control_registry_refuses_before_admission(self):
        for malformed in (None, (), []):
            root, regions, extra = _root(self)
            root.__dict__[X.CORTICAL_REGISTRY] = malformed
            held = dict(self.ledger.held)
            with self.assertRaises(ValueError):
                with N.packed_online_step((root,), max_scratch_synapses=100):
                    self.fail("malformed cortical registry yielded")
            self.assertEqual(self.ledger.held, held)
            self.assertEqual(extra.revision, 0)


    def test_global_control_admission_refusal_releases_projection_rollbacks_and_flags(self):
        root, regions, extra = _root(self)
        held = dict(self.ledger.held)
        self.ledger.deny = "joint transient cortical derivatives"
        with self.assertRaises(T.UltraTemporalPause):
            with N.packed_online_step((root,), max_scratch_synapses=100):
                self.fail("denied global derivative admission yielded")
        self.ledger.deny = None
        self.assertEqual(self.ledger.held, held)
        self.assertTrue(all("_ultra_native_deferred_step" not in owner.__dict__ for owner in root.__dict__[X.OWNER_REGISTRY]))
        self.assertIsNone(regions[0]._active_wave)


    def test_global_final_control_cleanup_failure_reports_committed_whole_update(self):
        root, regions, extra = _root(self)
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            with N.packed_online_step((root,), max_scratch_synapses=100):
                _run(self, root, regions)
                self.ledger.release_failure = "compact learned controls"
        self.assertTrue(raised.exception.committed)
        self.assertEqual(extra.revision, 1)
        self.assertEqual(regions[0].control_owner.revision, 1)
        self.ledger.release_failure = None
        regions[0].control_owner.retry_cleanup()

    def test_real_factory_domain_writer_spans_actual_forward_backward_and_commit(self):
        backend_type = importlib.import_module(PACKAGE + ".ultra_native_construction").UltraNativeConstruction
        backend = backend_type("joint:actual-domain", resources=self.ledger.hooks())
        self.addCleanup(backend.close)
        result = backend.build(lambda: backend.construct_cortical_region(1))
        self.addCleanup(result.close)
        region, domain = result.module, result.registry_domain
        with N.packed_online_step((region,), max_scratch_synapses=100):
            self.assertEqual(domain.execution_status()["exclusiveKind"], "learning")
            with domain.execution_read(kind="forward"):
                self.sequence(region, torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64),
                    learning=G.current_cortical_learning(region)).output.sum().backward()
            self.assertEqual(region.control_owner.revision, 0)
        self.assertIsNone(domain.execution_status()["exclusiveKind"])
        self.assertEqual(region.control_owner.revision, 1)


del _Fixture

if __name__ == "__main__":
    unittest.main()
