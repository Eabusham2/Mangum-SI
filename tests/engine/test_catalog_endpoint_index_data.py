"""Actual catalog-index FILE controls with wire DATA only, not neural proof.

No Root/MSS/Source, brain, model, tensor or trained owner is constructed. The
ordinary SQLite index/blob writer and reader themselves are exercised.
"""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile
import unittest

from omni_core.whole_brain_catalog import _blob, FORMAT
from omni_core.whole_brain_catalog_index import CatalogIndexWriter, catalog_index


@contextmanager
def component(rows):
    root = Path(tempfile.mkdtemp(prefix="omni-catalog-endpoint-DATA-"))
    completed = False
    def admit(size, label):
        if type(size) is not int or not 0 <= size <= 1048576:
            raise AssertionError("DATA index exceeded its bounded metadata control: " + label)
    def disk(size, label):
        if type(size) is not int or not 0 <= size <= shutil.disk_usage(root).free:
            raise OSError("Actual disk unavailable for small DATA index: " + label)
    writer = None
    try:
        sha = _blob(root, {"format": FORMAT, "version": 1, "previousSha256": None, "records": rows},
            admit=admit, reserve_disk=disk, cancelled=None)
        writer = CatalogIndexWriter(root, admit, disk, None)
        writer.add(sha, rows)
        pointer = writer.finish()
        writer = None
        with catalog_index(root, pointer, admit=admit) as reader:
            yield reader
        completed = True
    finally:
        if writer is not None:
            writer.close()
        if completed:
            shutil.rmtree(root)
        else:
            print("Preserved failed DATA-only catalog component:", root)


def rows():
    source = {"sourceKind": "basic-unified-mss", "sourceGeneration": "a" * 64}
    return [
        {"kind": "region", "id": "memory-region", "regionKind": "basic-memory"},
        *({"kind": "owner", "id": name, **source} for name in ("input-storage", "output-storage", "contact-storage")),
        {"kind": "owner", "id": "neuron-a", "canonicalAllocation": False, "storageOwnerId": "input-storage",
            "storageOwnerIds": ["input-storage", "output-storage"], **source},
        {"kind": "owner", "id": "neuron-b", "canonicalAllocation": False, "storageOwnerId": "output-storage", **source},
        {"kind": "membership", "id": "member-a", "regionId": "memory-region", "ownerId": "neuron-a"},
        {"kind": "membership", "id": "member-b", "regionId": "memory-region", "ownerId": "neuron-b"},
        {"kind": "bridge", "id": "contact", "ownerId": "contact-storage",
            "sourceRegionId": "neuron-a", "targetRegionId": "neuron-b", **source},
    ]


class CatalogEndpointIndexDataTests(unittest.TestCase):
    def test_new_owner_and_member_pages_keep_actual_contacts_and_storage_anchors(self):
        with component(rows()) as reader:
            records, anchors, _, _ = reader.page("owner", owner_id="neuron-a")
            self.assertIn("contact", {row["id"] for row in records})
            self.assertTrue({"neuron-b", "input-storage", "output-storage", "contact-storage"} <= {row["id"] for row in anchors})
            records, anchors, _, _ = reader.page("members", region_id="memory-region")
            self.assertIn("contact", {row["id"] for row in records})
            self.assertTrue({"input-storage", "output-storage", "contact-storage"} <= {row["id"] for row in anchors})
            # A contact-only overview introduces both endpoints as anchors;
            # their own real storage must be followed too, without a stub.
            records, anchors, _, _ = reader.page("overview")
            actual = {row["id"] for row in anchors}
            self.assertTrue({"neuron-a", "neuron-b", "input-storage", "output-storage", "contact-storage"} <= actual)

    def test_new_storage_anchor_is_validated_even_when_already_in_the_page(self):
        for patch in ({"sourceGeneration": "b" * 64}, {"canonicalAllocation": False, "storageOwnerId": "contact-storage"}):
            data = [dict(row, **patch) if row["id"] == "input-storage" else row for row in rows()]
            with component(data) as reader:
                with self.assertRaisesRegex(ValueError, "SAME-MSS canonical owner"):
                    reader.page("all")


if __name__ == "__main__":
    unittest.main()
