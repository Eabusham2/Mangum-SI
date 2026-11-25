"""Tiny real owner callback fence; no full model/brain or training pipeline."""
from __future__ import annotations
import unittest
from unittest.mock import patch

from . import test_ultra_native_connected as fixture


class TopologyCaptureGuard(unittest.TestCase):
    def test_all_public_learned_mutations_are_fenced_before_topology_reservation(self):
        case = fixture.UltraNativeConnectedTests(methodName="test_divergent_same_namespace_parents_keep_original_ids_and_get_distinct_qualified_addresses")
        case.setUp(); self.addCleanup(case.doCleanups)
        with patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder ctor forbidden")):
            parent = case.parent("capture-guard", "region")
        result, calls = parent.component.result, []
        projection = result.module.memory_bridge.owner
        before = fixture.F.ultra_native_checksum((result.module,))
        def callback(purpose):
            if purpose == "Ultra retained slow topology maps, lifetime prefixes and private RNG":
                calls.append(True)
                with self.assertRaises(RuntimeError): projection.configure_packed_stability(enabled=True, strength=.025)
                with self.assertRaises(RuntimeError): result.module.router.synapses.close()
                with self.assertRaises(RuntimeError): result.cortical_owners[0].close()
                with self.assertRaises(RuntimeError): result.module.memory.close()
        case.ledger.callback = callback
        with result.registry_domain.slow_transaction():
            anchor = result.registry_domain.capture_topology_anchor((result.module,))
        case.ledger.callback = None
        anchor.close()
        self.assertTrue(calls)
        self.assertEqual(fixture.F.ultra_native_checksum((result.module,)), before)


if __name__ == "__main__": unittest.main()
