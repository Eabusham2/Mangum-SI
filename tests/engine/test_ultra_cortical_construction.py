"""Actual tiny cortical source/factory lifetime, never a decoder or brain."""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

import torch
from torch import nn

import test_ultra_native_construction as base

B, N, U, F, R, PACKAGE = base.B, base.N, base.U, base.F, base.R, base.PACKAGE

X = importlib.import_module(PACKAGE + ".ultra_torch_cortex")
CO = importlib.import_module(PACKAGE + ".ultra_native_cortical_ownership")
NC = importlib.import_module(PACKAGE + ".native_projection_construction")


class CorticalConstructionCases(unittest.TestCase):
    setUpClass = classmethod(lambda cls: torch.set_num_threads(1))
    setUp = base.DirectConstructionCases.setUp
    cleanup = base.DirectConstructionCases.cleanup
    backend = base.DirectConstructionCases.backend
    build = base.DirectConstructionCases.build
    pool = base.DirectConstructionCases.pool

    def test_direct_cortex_owns_actual36_projections_controls_and_view_lifetime(self):
        backend = self.backend()
        with patch.object(N.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("legacy source allocation")):
            result = self.build(backend, lambda: backend.construct_cortical_region(2))
        region = result.module
        self.assertIs(type(region), X.UltraTorchCorticalRegion)
        self.assertTrue(region.best_pick_enabled)
        self.assertEqual(len(result.owners), 36)
        self.assertEqual(result.cortical_regions, (region,))
        self.assertEqual(result.cortical_owners, (region.control_owner,))
        self.assertEqual(region.__dict__[CO.CORTICAL_REGISTRY], (region.control_owner,))
        self.assertEqual(R.ultra_native_owners(region), tuple(region.projection_owners))
        self.assertTrue(all(owner.scale == 1 for owner in result.owners))
        inventory = result.inventory()
        self.assertEqual(inventory["corticalRegionCount"], 1)
        self.assertEqual(inventory["corticalControlPayloadBytes"], region.control_owner.required_bytes(2))
        self.assertTrue(result.receipt()["projectionOnlyCheckpointOmitsCortex"])
        self.assertFalse(result.receipt()["completeHostNeuralCheckpointVerified"])
        result.close()
        self.assertTrue(region._closed)
        self.assertTrue(region.control_owner._closed)

    def test_paged_cortex_uses_one_pool_and_factory_close_retires_actual_cursor(self):
        pool = self.pool()
        backend = self.backend(page_pool=pool)
        result = self.build(backend, lambda: backend.construct_cortical_region(2))
        region = result.module
        self.assertTrue(all(owner.paged_state_pool is pool for owner in result.owners))
        self.assertTrue(all(owner.activity_state_format == "paged-integer-v3" for owner in result.owners))
        with torch.no_grad():
            trajectory = region.sequence(torch.tensor([[[0.1, -0.2], [0.4, 0.3]]]))
        cursor = trajectory.cursor
        self.assertTrue(bool(torch.isfinite(trajectory.output).all()))
        trajectory.close()
        result.close()
        self.assertTrue(cursor._closed)
        self.assertTrue(all(owner._closed for owner in result.owners))

    def test_private_cortical_initialization_leaves_process_rng_unchanged(self):
        backend = self.backend()
        before = torch.get_rng_state().clone()
        result = self.build(backend, lambda: backend.construct_cortical_region(2))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(backend.committed_counter, 37)
        self.assertEqual(len(result.cortical_owners), 1)

    def test_control_admission_failure_cleans_all_unpublished_contacts_and_retries(self):
        backend = self.backend()
        self.ledger.deny = "compact learned controls"
        with self.assertRaises(RuntimeError): backend.build(lambda: backend.construct_cortical_region(2))
        self.assertEqual(backend.committed_counter, 0)
        self.assertEqual(len(self.ledger.held), 1)  # Only reusable backend namespace.
        result = self.build(backend, lambda: backend.construct_cortical_region(2))
        self.assertEqual(len(result.owners), 36)

    def test_unused_cortical_region_cannot_escape_result_lifetime(self):
        backend = self.backend()
        def source():
            backend.construct_cortical_region(2)
            return N.PackedAdaptiveBitLinear(2, 2)
        with self.assertRaisesRegex(ValueError, "cortical"):
            backend.build(source)
        self.assertEqual(backend.committed_counter, 0)
        self.assertEqual(len(self.ledger.held), 1)

    def test_raw_control_mutation_before_publish_is_not_hidden_by_unchanged_revision(self):
        backend = self.backend()
        def source():
            region = backend.construct_cortical_region(2)
            values = next(iter(region.control_owner.codes["I"].values()))
            values[0] = 0 if values[0] else 1
            return region
        with self.assertRaisesRegex(B.UltraNativeConstructionError, "changed"):
            backend.build(source)
        self.assertEqual(backend.committed_counter, 0)
        self.assertEqual(len(self.ledger.held), 1)

    def test_domain_cortical_registry_validates_real_subtrees_and_aliases(self):
        backend = self.backend()
        def source():
            root = nn.Module()
            root.region = backend.construct_cortical_region(2)
            root.alias = root.region
            return root
        result = self.build(backend, source)
        control = result.module.region.control_owner
        self.assertEqual(result.module.__dict__[CO.CORTICAL_REGISTRY], (control,))
        self.assertEqual(control.__dict__[CO.CORTICAL_REGISTRY], (control,))
        result.registry_domain._current()
        result.module.region.__dict__[CO.CORTICAL_REGISTRY] = ()
        with self.assertRaisesRegex(F.UltraNativeFactoryError, "cortical"):
            result.registry_domain._current()

    def test_constructor_shim_is_inert_outside_scope_and_returns_actual_owned_region_inside(self):
        self.assertIsNone(NC.construct_native_cortical_region(2))
        backend = self.backend()
        result = self.build(backend, lambda: NC.construct_native_cortical_region(2))
        self.assertIs(type(result.module), X.UltraTorchCorticalRegion)
        self.assertEqual(result.cortical_regions, (result.module,))
        self.assertIsNone(NC.construct_native_cortical_region(2))

    def test_actual_factory_domain_cortex_joins_checksum_cache_and_runtime_audit(self):
        fingerprints = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")
        backend = self.backend()
        result = self.build(backend, lambda: backend.construct_cortical_region(1))
        region = result.module
        original = fingerprints.ultra_native_checksum((region,), chunk_bytes=3)
        signature = R.ultra_generation_signature(region)
        audit = R.ultra_native_runtime_audit(region)
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["canonicalPackedProjectionOwners"], 36)
        self.assertEqual(audit["canonicalCorticalControlOwners"], 1)
        self.assertEqual(audit["canonicalPackedOwners"], 37)
        self.assertEqual(audit["packedCorticalControlBytes"], 6 * len(X.CONTROL_NAMES))
        self.assertFalse(audit["fullBrainArchitectureVerified"])
        value = region.control_owner.get_extra_state()
        region.control_owner.set_extra_state(value)
        self.assertEqual(fingerprints.ultra_native_checksum((region,)), original)
        self.assertNotEqual(R.ultra_generation_signature(region), signature)
        result.registry_domain._current()


if __name__ == "__main__": unittest.main()
