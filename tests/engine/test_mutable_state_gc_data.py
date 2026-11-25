"""File-DATA GC checks only; no brain, model, restore or Source is issued."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from omni_core.offload import MutableStateStore, ResourcePolicy, _canonical_sha


class MutableStateGcDataTests(unittest.TestCase):
    def _store(self):
        root = Path(tempfile.mkdtemp(prefix="omni-mss-gc-data-"))
        return root, MutableStateStore(root, "gc-data", ResourcePolicy(root))

    def _generation(self, root, byte):
        # Opaque bytes intentionally are NOT a loadable tensor/model snapshot.
        payload = bytes([byte])
        checksum = hashlib.sha256(payload).hexdigest()
        (root / "blobs").mkdir(exist_ok=True)
        (root / "blobs" / (checksum + ".safetensors")).write_bytes(payload)
        body = {"format": "omni-mutable-state", "formatVersion": 1,
            "roles": {role: {"sha256": checksum, "path": "blobs/" + checksum + ".safetensors"}
                for role in ("core", "plasticity", "optimizer")}}
        generation = _canonical_sha(body)
        path = root / "generations" / generation / "manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({**body, "contentSha256": generation}), encoding="utf-8")
        return {"activeGeneration": generation, "contentSha256": generation,
            "generationManifest": "generations/" + generation + "/manifest.json"}, path, checksum

    def test_provenance_retains_only_ancestry_json_not_its_old_blobs(self):
        root, store = self._store()
        try:
            ancestry, ancestry_path, ancestry_blob = self._generation(root, 1)
            active, active_path, active_blob = self._generation(root, 2)
            _unused, unused_path, unused_blob = self._generation(root, 3)
            original = ancestry_path.read_bytes()
            result = store.prune_unreferenced([active],
                metadata_only_generations=(ancestry["activeGeneration"],))
            self.assertTrue(result["completed"])
            self.assertEqual(ancestry_path.read_bytes(), original)
            self.assertTrue(active_path.is_file())
            self.assertFalse(unused_path.exists())
            self.assertTrue((root / "blobs" / (active_blob + ".safetensors")).is_file())
            for checksum in (ancestry_blob, unused_blob):
                self.assertFalse((root / "blobs" / (checksum + ".safetensors")).exists())
        except BaseException:
            print("Retained failed GC FILE-DATA:", root)
            raise
        else:
            shutil.rmtree(root)

    def test_invalid_provenance_identity_abandons_gc_before_removing_anything(self):
        root, store = self._store()
        try:
            active, active_path, active_blob = self._generation(root, 4)
            _unused, unused_path, unused_blob = self._generation(root, 5)
            result = store.prune_unreferenced([active], metadata_only_generations=("../foreign",))
            self.assertFalse(result["completed"])
            self.assertTrue(active_path.is_file())
            self.assertTrue(unused_path.is_file())
            for checksum in (active_blob, unused_blob):
                self.assertTrue((root / "blobs" / (checksum + ".safetensors")).is_file())
        except BaseException:
            print("Retained failed GC FILE-DATA:", root)
            raise
        else:
            shutil.rmtree(root)
