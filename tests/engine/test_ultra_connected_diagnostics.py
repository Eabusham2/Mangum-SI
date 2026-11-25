"""Qualified duplicate native IDs in actual tiny-operator diagnostics.

Reused setup/helpers were inspected in full; no full brain/decoder constructor,
reply, corpus or app training executes. Local gradient-to-code updates only.
"""
from __future__ import annotations
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import test_ultra_native_connected as fixture


A = importlib.import_module(fixture.PACKAGE + ".ultra_parameter_diagnostics")


class QualifiedDiagnostics(unittest.TestCase):
    def test_each_preserved_duplicate_owner_is_counted_and_measured_independently(self):
        case = fixture.UltraNativeConnectedTests(methodName="test_divergent_same_namespace_parents_keep_original_ids_and_get_distinct_qualified_addresses")
        case.setUp(); self.addCleanup(case.doCleanups)
        with patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder ctor forbidden")):
            left, right = case.parent("same-source", "left"), case.parent("same-source", "right")
            forest = case.compose((left, right))
        roots = tuple(zip(("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"), case.roots(forest)))
        with tempfile.TemporaryDirectory(prefix="native-qualified-delta-") as directory:
            journal = A.UltraParameterDeltaJournal(roots, directory=Path(directory), reserve_ram=lambda _size: True,
                reserve_disk=lambda *_args: None)
            self.addCleanup(journal.close)
            expected = sum(1 + int(owner.bias_matrix is not None) for owner in forest.owners)
            expected += sum(len(owner._blocks) for owner in forest.recurrence_owners)
            self.assertEqual(journal.inventory()["matrixCount"], expected)
            self.assertEqual(journal.delta_norm(), 0.)
            a, b = left.component.root.memory_bridge.owner, right.component.root.memory_bridge.owner
            self.assertEqual(a.owner_id, b.owner_id)
            a.learn_from_gradient(fixture.torch.ones(1, 16), fixture.torch.full((1, 1), -200.))
            first = journal.delta_norm()
            self.assertGreater(first, 0.)
            b.learn_from_gradient(fixture.torch.ones(1, 16), fixture.torch.full((1, 1), -200.))
            self.assertAlmostEqual(journal.delta_norm() ** 2, 2 * first ** 2, places=6)
            journal.close()


if __name__ == "__main__": unittest.main()
