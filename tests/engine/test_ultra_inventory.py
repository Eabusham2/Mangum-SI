"""Actual constructor-map accounting, without tensors or brain construction."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_inventory_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
U = importlib.import_module(PACKAGE + ".ultra_inventory")
N = importlib.import_module(PACKAGE + ".native_architecture")

SHAPE = {"dModel": 64, "layers": 2, "feedForward": 192, "nHeads": 4,
    "vsaDimensions": 256, "routerNeurons": 64, "modalityChannels": 16,
    "imageSize": 16, "audioSamples": 256, "videoFrames": 4,
    "workingMemoryItems": 32768, "workspaceLatents": 8192, "vocabSize": 261, "liquidMode": "cfc"}


class UltraInventoryTests(unittest.TestCase):
    def test_native_cortical_geometry_uses_current_pure_control_families(self):
        cortex = importlib.import_module(PACKAGE + ".ultra_cortex")
        dynamics = importlib.import_module(PACKAGE + ".ultra_dynamics")
        coordination = importlib.import_module(PACKAGE + ".ultra_coordination_layout")
        value = U.ultra_cortical_inventory(SHAPE)
        self.assertEqual(value["projectionOwners"], len(cortex.CORTICAL_ROLES) ** 2)
        self.assertEqual(value["learnedCellControlCount"], len(cortex.CORTICAL_ROLES) * SHAPE["dModel"] *
            (len(dynamics._CONTROL_RANGES) + len(coordination.COORDINATION_RANGES)))
        self.assertEqual(value["compactControlPayloadBytes"], 23084)
        self.assertEqual(value["minimumFloat32CursorPayloadBytes"], 25864)
        self.assertEqual(value["packedLearnedBytes"], 202752)
        for bad in (0, -1, True, 1.5, 1 << 53):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                U.ultra_cortical_inventory({"dModel": bad})

    def test_reuses_every_actual_native_projection_and_repeat(self):
        layouts = []
        old = N.native_core_inventory(SHAPE, "block-sparse-v1", 2, layouts.append)
        ultra = U.ultra_projection_inventory(SHAPE)
        self.assertEqual(ultra["logicalParameters"], old["logicalParameters"])
        self.assertEqual(ultra["packedSignBytes"], old["packedWeightBytes"])
        self.assertEqual(ultra["projectionOwners"], old["packedOwners"])
        self.assertEqual(ultra["projectionOwners"], sum(row["repeat"] for row in layouts))
        expected = {2: 0, 5: 0, 4: 0}
        for layout in layouts:
            # Independent per-row bit count, including skinny bias vectors.
            lengths = [layout["inputFeatures"]] * layout["outputFeatures"]
            if layout["biasColumns"]:
                lengths.append(layout["biasColumns"])
            for bits in expected:
                expected[bits] += layout["repeat"] * sum((length * bits + 7) // 8 for length in lengths)
        self.assertEqual(ultra["packedSignBytes"], expected[2])
        self.assertEqual(ultra["packedStrengthBytes"], expected[5])
        self.assertEqual(ultra["packedResistanceBytes"], expected[4])
        self.assertEqual(ultra["packedLearnedBytes"], sum(expected.values()))

    def test_observer_does_not_change_archived_native_arithmetic(self):
        for mode in ("cfc", "ltc"):
            for version in (1, 2):
                shape = dict(SHAPE, liquidMode=mode)
                self.assertEqual(N.native_core_inventory(shape, "block-sparse-v1", version),
                    N.native_core_inventory(shape, "block-sparse-v1", version, lambda _record: None))

    def test_distinct_owner_charges_and_aliases_are_not_double_billed(self):
        inventory = U.UltraResourceInventory()
        inventory.register(U.UltraOwnerCharge("cortex", 100, 20, 30, 40, 50))
        inventory.register(U.UltraOwnerCharge("temporal", activity_bytes=70, scratch_bytes=10))
        inventory.reference("brain-map:cortex", "cortex")
        totals = inventory.require_fits(320)
        self.assertEqual(totals["admissionBytes"], 320)
        self.assertEqual(totals["canonicalOwnerCount"], 2)
        self.assertEqual(totals["aliasCount"], 1)
        self.assertEqual(inventory.totals(concurrent_scratch=False)["admissionBytes"], 310)

    def test_allocation_pressure_never_discards_registered_mechanisms(self):
        inventory = U.UltraResourceInventory()
        inventory.register(U.UltraOwnerCharge("all-roles", activity_bytes=123))
        before = inventory.totals()
        with self.assertRaisesRegex(MemoryError, "no mechanism was disabled"):
            inventory.require_fits(122)
        self.assertEqual(inventory.totals(), before)

    def test_duplicate_unknown_or_overflowing_owner_is_atomic(self):
        inventory = U.UltraResourceInventory()
        inventory.register(U.UltraOwnerCharge("original", activity_bytes=1))
        before = inventory.totals()
        for operation in (lambda: inventory.register(U.UltraOwnerCharge("original", activity_bytes=10)),
                          lambda: inventory.reference("missing", "unknown"),
                          lambda: inventory.register(U.UltraOwnerCharge("too-large", packed_learned_bytes=(1 << 53) - 1))):
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(inventory.totals(), before)


if __name__ == "__main__":
    unittest.main()
