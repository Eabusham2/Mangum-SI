"""Pure descriptor contracts; synthetic headers are not runtime proof."""
from __future__ import annotations

import copy
import hashlib
import importlib
from pathlib import Path
import sys
import types
import unittest


PACKAGE = "_ultra_connected_architecture_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
A = importlib.import_module(PACKAGE + ".ultra_connected_architecture")
N = importlib.import_module(PACKAGE + ".ultra_native_architecture")
BASE = importlib.import_module(PACKAGE + ".native_architecture")
S = importlib.import_module(PACKAGE + ".ultra_state_store")


def shape(width=2, *, layers=1):
    return dict(dModel=width, layers=layers, feedForward=width * 2, nHeads=1,
        vsaDimensions=width * 8, routerNeurons=width, modalityChannels=1,
        imageSize=8, audioSamples=16, videoFrames=2, workingMemoryItems=8,
        workspaceLatents=8, vocabSize=261, liquidMode="cfc")


def parent(name, region, *, architecture=None):
    actual = {key: index + 1 for index, key in enumerate(A.ACTUAL_INVENTORY_FIELDS)}
    actual.update(projectionOwners=40, corticalOwners=1, parallelContactSlots=7, activeParallelContacts=3)
    return dict(regionId=region, parentIds=[name], sourceBrainId=name,
        architecture=architecture or N.make_ultra_native_architecture(shape(), {"fixture": "metadata-only"}),
        sourceMetadataSha256=hashlib.sha256(name.encode()).hexdigest(), sourceCatalogSha256="b" * 64,
        sourceComplete={"format": "omni-ultra-complete-brain-state", "version": 1,
            "pointer": S.StatePointer("brain-ultra-complete:" + hashlib.sha256(name.encode()).hexdigest(),
                "gen-" + "a" * 32, 3, "c" * 64).record(), "metadataSha256": "d" * 64},
        actualInventory=actual)


def descriptor():
    return A.make_connected_native_architecture(shape(4), [parent("left", "r/μ"), parent("right", "r/右")],
        {"proof": "synthetic-contract-only", "device": "cpu"})


class ConnectedArchitectureCases(unittest.TestCase):
    def test_current_geometry_requires_actual_owner_config_and_complete_growth_chronology(self):
        journal = importlib.import_module(PACKAGE + ".ultra_geometry_journal")
        source = parent("grown", "grown-region")
        birth, current = (2, 4, 1, 2), (4, 8, 1, 4)
        record = journal.WidthRecord(0, "single", "", birth, current, (), (), ((0, 0, 2),), "a" * 64, b"a", b"b")
        timeline = dict(format=journal.FORMAT, version=1, domainOwner="actual-native-source", scope="single", targetPath="",
            birthGeometry=journal.geometry_dict(birth), currentGeometry=journal.geometry_dict(current),
            baseExperts=0, baseDepth=1, baseRouterNeurons=2, baseRegionEnds=[2], birthParentWidths=[], currentParentWidths=[],
            events=[journal.encode_event(journal.GeometryEvent("width", 2, record), 0)])
        timeline["sha256"] = journal.digest(timeline)
        source["currentGeometry"] = dict(format="omni-ultra-current-parent-geometry", version=1, scope="single",
            geometry=journal.geometry_dict(current), geometryTimelineSha256=timeline["sha256"])
        metadata = dict(config=journal.geometry_dict(current), ultra_geometry_timeline=timeline,
            mutable_state=dict(pointer=dict(owner="actual-native-source")))
        self.assertEqual(A.require_connected_parent_geometry(source, metadata), journal.geometry_dict(current))
        foreign = copy.deepcopy(metadata); foreign["mutable_state"]["pointer"]["owner"] = "different-native-source"
        with self.assertRaisesRegex(ValueError, "immutable source journal"):
            A.require_connected_parent_geometry(source, foreign)
        stale = copy.deepcopy(metadata); stale["config"]["d_model"] = 2
        with self.assertRaisesRegex(ValueError, "source config"):
            A.require_connected_parent_geometry(source, stale)
        omitted = copy.deepcopy(source); omitted.pop("currentGeometry")
        with self.assertRaisesRegex(ValueError, "source config"):
            A.require_connected_parent_geometry(omitted, metadata)
        corrupt = copy.deepcopy(metadata); corrupt["ultra_geometry_timeline"]["events"][0]["record"]["coordinateSegments"] = [[0, 0, 1]]
        with self.assertRaises(ValueError):
            A.require_connected_parent_geometry(source, corrupt)

    def assert_rejected(self, value, expression):
        value["sha256"] = BASE.native_architecture_sha256(value)
        with self.assertRaisesRegex((ValueError, TypeError), expression):
            A.validate_connected_native_architecture(value)

    def test_exact_actual_parent_census_plus_new_bridge_not_fresh_summed_decoder(self):
        value = descriptor()
        self.assertEqual(N.validate_ultra_native_architecture(value), value)
        self.assertEqual(BASE.validate_native_architecture(value), value)
        self.assertEqual(value["connected"]["parents"][0]["regionId"], "r/μ")
        total = value["inventory"]["parentActualInventory"]
        self.assertEqual(total["projectionOwners"], 80)
        self.assertEqual(value["inventory"]["projectionOwners"],
            80 + value["connected"]["bridgeInventory"]["projectionOwners"])
        self.assertEqual(total["maximumPackedOwnerBytes"],
            value["connected"]["parents"][0]["actualInventory"]["maximumPackedOwnerBytes"])
        self.assertIsNone(value["inventory"]["newRootPersistedPhysicalPayloadBytes"])
        self.assertNotEqual(value["inventory"].get("logicalParameters"), N.ultra_fresh_inventory(shape(4))["logicalParameters"])

    def test_recursive_parent_architecture_preserves_proofs_and_exact_global_shape(self):
        inner = descriptor()
        outer = A.make_connected_native_architecture(shape(6),
            [parent("merged", "nested", architecture=inner), parent("third", "tail")], {})
        self.assertEqual(outer["connected"]["parents"][0]["architecture"], inner)
        changed = copy.deepcopy(outer)
        changed["connected"]["parents"][0]["architecture"]["sha256"] = "0" * 64
        self.assert_rejected(changed, "hash")

    def test_unknown_fields_and_measured_quality_cannot_be_smuggled(self):
        value = descriptor(); value["connected"]["parents"][0]["extra"] = 0
        self.assert_rejected(value, "fields")
        value = descriptor(); value["qualityEvidence"] = "verified-human-equivalent"
        self.assert_rejected(value, "quality")
        value = descriptor(); value["connected"]["parents"][0]["actualInventory"]["projectionOwners"] = True
        self.assert_rejected(value, "census")

    def test_source_pointer_and_aliases_belong_to_exact_original_sources(self):
        value = descriptor(); value["connected"]["parents"][1]["parentIds"] = ["left", "right"]
        self.assert_rejected(value, "alias")
        value = descriptor(); value["connected"]["parents"][0]["sourceComplete"]["pointer"]["owner"] = "foreign"
        self.assert_rejected(value, "another original brain")
        value = descriptor(); value["connected"]["parents"][0]["sourceCatalogSha256"] = "f" * 63
        self.assert_rejected(value, "digest")

    def test_forged_census_bridge_and_geometry_fail_even_with_valid_outer_hash(self):
        value = descriptor(); value["inventory"]["projectionOwners"] += 1
        self.assert_rejected(value, "aggregate")
        value = descriptor(); value["connected"]["bridgeInventory"]["logicalParameters"] += 1
        self.assert_rejected(value, "bridge inventory")
        value = descriptor(); value["shape"]["layers"] += 1
        self.assert_rejected(value, "geometry")
        value = descriptor(); value["connected"]["parents"][0]["actualInventory"]["activeParallelContacts"] = 8
        self.assert_rejected(value, "contact closure")

    def test_safe_integer_and_bounded_recursion_limits(self):
        value = descriptor()
        for source in value["connected"]["parents"]:
            source["actualInventory"]["allocatedConnectionSlots"] = (1 << 53) - 1
        self.assert_rejected(value, "safe exact")
        with self.assertRaisesRegex(ValueError, "bounded"):
            A.validate_connected_native_architecture(descriptor(), _depth=17)

    def test_hash_covers_unicode_sources_and_original_current_proof_bytes(self):
        value = descriptor()
        changed = copy.deepcopy(value)
        changed["connected"]["parents"][0]["sourceMetadataSha256"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            A.validate_connected_native_architecture(changed)
        changed["sha256"] = BASE.native_architecture_sha256(changed)
        self.assertEqual(A.validate_connected_native_architecture(changed), changed)
        self.assertNotEqual(value["sha256"], changed["sha256"])


if __name__ == "__main__":
    unittest.main()
