"""File-only evolution custody over an explicitly retained actual checkpoint.

Opt in with OMNI_ULTRA_EVOLUTION_FILE_SOURCE. No fixture regeneration,
AdaptiveBrain/OmniDecoder construction, checkpoint runtime load or learning.
The simulated workstation policy exercises real shared lease/file ownership;
it is not device-memory/throughput or generated-model acceptance evidence.
"""
import copy
import importlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import PACKAGE

E = importlib.import_module(PACKAGE + ".ultra_evolution_checkpoint")
O = importlib.import_module(PACKAGE + ".offload")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
B = importlib.import_module(PACKAGE + ".brain")
N = importlib.import_module(PACKAGE + ".model")
H = importlib.import_module(PACKAGE + ".ultra_native_brain_host")


class UltraEvolutionCheckpointFileTests(unittest.TestCase):
    def setUp(self):
        selected = os.environ.get("OMNI_ULTRA_EVOLUTION_FILE_SOURCE")
        if selected is None: self.skipTest("explicit retained actual native checkpoint source is required")
        self.source = Path(selected).resolve()
        if not (self.source / "brain.json").is_file(): self.fail("the explicitly selected native checkpoint is missing")
        temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-evolution-files-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.ledger = L.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.MIB, shared_resource_owner_id="file-only-native-evolution",
            shared_storage_pool_bytes=2 * O.GIB, shared_ledger=self.ledger,
            reading_provider=lambda: O.ResourceReading(16 * O.GIB, 12 * O.GIB, O.MIB, 128 * O.GIB, 100 * O.GIB))
        self.labels = {}
        reserve = self.policy.reserve_ram
        def traced(size, purpose):
            lease = reserve(size, purpose)
            self.labels[lease._lease.token] = (size, purpose)
            return lease
        self.policy.reserve_ram = traced
        self.sources = []
        self.addCleanup(self.cleanup)
        for owner, field in ((B.AdaptiveBrain, "__init__"), (B.AdaptiveBrain, "load"),
                (N.OmniDecoder, "__init__"), (H.UltraNativeBrainHost, "__init__")):
            guard = patch.object(owner, field, side_effect=AssertionError("no brain/model construction/load in file-only fixture"))
            guard.start(); self.addCleanup(guard.stop)

    def cleanup(self):
        for source in reversed(self.sources): source.close()
        with self.ledger._transaction() as connection:
            remaining = [(self.labels.get(token), state) for token, state in connection.execute("SELECT token,state FROM leases WHERE kind='ram'")]
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0, remaining)

    def open(self, path=None):
        source = E.UltraEvolutionCheckpointSource.open(path or self.source, "evolution-file-only", policy=self.policy)
        self.sources.append(source); return source

    def stage(self, original, name):
        source = E.UltraEvolutionCheckpointSource.stage(original, self.root / name, "evolution-file-only", policy=self.policy)
        self.sources.append(source); return source

    def test_actual_complete_parent_closure_and_copy_have_real_receipts_without_legacy_files(self):
        source = self.open(); before = source.receipt()
        self.assertIs(E.validate_checkpoint_receipt(before), before)
        copied = self.stage(source.engine, "copy")
        after = copied.receipt()
        self.assertEqual(after["brainId"], before["brainId"])
        self.assertEqual(after["metadataSha256"], before["metadataSha256"])
        self.assertEqual(after["completeParent"], before["completeParent"])
        self.assertGreater(after["physicalCheckpointBytes"], 0)
        names = {name for name, _path, _size, _sha in copied.files()}
        self.assertIn("brain.json", names)
        self.assertTrue(any(name.startswith("ultra-state/neural/") and name.endswith("/manifest.json") for name in names))
        self.assertNotIn("core.safetensors", names); self.assertNotIn("plasticity.safetensors", names)
        malformed = copy.deepcopy(after); malformed["physicalCheckpointBytes"] += 1
        with self.assertRaises(ValueError): E.validate_checkpoint_receipt(malformed)
        with self.assertRaises(ValueError): E.UltraEvolutionCheckpointSource(True, source.source, source.holdouts)

    def test_new_selected_copy_does_not_claim_its_original_writable_path_stays_unchanged(self):
        first = self.stage(self.source, "first")
        second = self.stage(first.engine, "second")
        receipt = second.receipt()
        # This is exclusively our temporary owned copy, never retained user
        # evidence. A separately staged immutable source must stand alone.
        (first.engine / "brain.json").write_bytes(b"fixture changed the original temporary file")
        with self.assertRaises(ValueError): first.validate()
        self.assertTrue(second.validate())
        self.assertEqual(second.receipt(), receipt)


if __name__ == "__main__": unittest.main()
