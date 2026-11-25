"""Tiny native merged/nested map proof, not a whole app/parent checkpoint."""
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.engine import test_ultra_native_connected as fixture
from test_ultra_whole_brain_inspection import _Resources

CAT = importlib.import_module(fixture.PACKAGE + ".ultra_whole_brain_catalog")
STORE = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")
W = importlib.import_module(fixture.PACKAGE + ".whole_brain_inspection")
META = importlib.import_module(fixture.PACKAGE + ".ultra_inspection_connected")


class QualifiedNativeCatalogCases(unittest.TestCase):
    setUp = fixture.UltraNativeConnectedTests.setUp
    cleanup = fixture.UltraNativeConnectedTests.cleanup
    backend = fixture.UltraNativeConnectedTests.backend
    parent = fixture.UltraNativeConnectedTests.parent
    compose = fixture.UltraNativeConnectedTests.compose
    roots = staticmethod(fixture.UltraNativeConnectedTests.roots)

    def test_actual_nested_native_sources_keep_qualified_owners_and_all_role_contacts(self):
        inner = self.compose((self.parent("native:shared-é", "left-𐐀"), self.parent("native:shared-é", "right")))
        liquid = fixture.torch.tensor([[.1, -.2]], dtype=fixture.torch.float32)
        component = fixture.D.UltraConnectedComponent("prior-merge", ("prior-parent",), inner,
            inner.learned_checksum(), hashlib.sha256(liquid.numpy().tobytes()).hexdigest())
        outer = self.compose((fixture.J.UltraNativeParent(component, fixture._config(2), liquid), self.parent("native:shared-é", "new-right")))
        memory = outer.root.memory
        memory.neurons["actual-memory"] = {"id": "actual-memory", "activation": .1, "exposures": 1}
        memory.neuron_vectors["actual-memory"] = fixture.torch.ones(memory.neuron_vectors.dimensions)
        resources = _Resources()
        @contextmanager
        def reserve(size, purpose):
            lease = resources.reserve_ram(size, purpose)
            try: yield lease
            finally: lease.release()
        with tempfile.TemporaryDirectory(prefix="omni-ultra-qualified-map-") as name:
            engine = Path(name).resolve()
            (engine / "ultra-state").mkdir()
            stores = [STORE.UltraStateStore(engine / "ultra-state" / role, scope,
                metadata_budget_bytes=8 * 1024 * 1024, chunk_bytes=65536, max_depth=128,
                max_nodes=1000000, reserve=reserve, reserve_spill=resources.reserve_spill)
                for role, scope in (("neural", "actual-qualified-fixture"), ("memory", memory.owner_id))]
            neural_store, memory_store = stores
            root, _modules = fixture.NS._roots(self.roots(outer))
            adapter = fixture.NS.UltraNativeNeuralState(root, neural_store, resources=self.ledger.hooks())
            try:
                with adapter.save_boundary() as neural, memory.save_boundary() as mem:
                    neural_receipt, memory_pointer = neural.save_streamed(1), mem.save(memory_store, 1)
                    metadata = {"brain_id": "native-connected-map", "attention_overlay": {},
                        "mutable_state": {"format": "omni-ultra-native-neural-component", "version": 1, "pointer": neural_receipt["pointer"]},
                        "substrate": {"persistence": {"format": "omni-ultra-native-memory-component", "version": 1,
                            "pointer": memory_pointer.record(), "counts": {"neurons": 1, "assemblies": 0, "synapses": 0}}}}
                    metadata["whole_brain_catalog"] = CAT.publish_ultra_whole_brain_catalog(
                        SimpleNamespace(brain_id=metadata["brain_id"]), metadata, engine,
                        neural_store=neural_store, memory_store=memory_store, neural_boundary=neural,
                        memory_boundary=mem, resources=resources)
                    mem.mark_committed()
                (engine / "brain.json").write_bytes(CAT.canonical(metadata))
                self.assertEqual(metadata["whole_brain_catalog"]["counts"]["bridges"], 3 * 36 + 2 * 3 * 2)
                with CAT.native_source(engine, metadata, lambda *_: None) as (source, index, _):
                    state = source.states["neural"]
                    descriptor, addresses = META.connected_neural_metadata(state)
                    self.assertEqual(state["version"], 3)
                    self.assertTrue(any(value["regionId"].startswith("[") for value in addresses.values()))
                    self.assertEqual(descriptor["sha256"], outer.domain.descriptor()["sha256"])
                    actual_regions, actual_exchanges = META.connected_neural_topology(state, descriptor, addresses)
                    self.assertEqual(len(actual_regions), 4)
                    self.assertEqual(len(actual_exchanges), 12)
                    self.assertEqual({row["kind"] for row in actual_exchanges}, {"workspace", "cortical", "argument"})
                    bridges = [index.row(row) for row in index.database.execute("SELECT id,shard,ordinal FROM records WHERE kind='bridge'")]
                    regional = [row for row in bridges if row["exchange"] == "ultra-region-projection"]
                    self.assertEqual({row["nativeProjectionOwnerId"] for row in regional}, {row["projectionOwner"] for row in actual_exchanges})
                    self.assertTrue(all(row["sourceManifestSha256"] == neural_receipt["pointer"]["manifestSha256"] and not row["firingObserved"] for row in regional))
                    region_records = [index.row(row) for row in index.database.execute("SELECT id,shard,ordinal FROM records WHERE kind='region'")]
                    nested_regions = [row for row in region_records if row["regionKind"] == "ultra-native-region"]
                    self.assertEqual(len(nested_regions), 2)
                    self.assertTrue(all(row["lineage"]["nativeConnectedRegionPath"][0] == "prior-merge" for row in nested_regions))
                    topology_bad = dict(state); topology_bad["views"] = [dict(view) for view in state["views"]]
                    exchange_bad = next(view for view in topology_bad["views"] if view["type"] == "RegionExchange" and view["aliasOf"] == view["path"])
                    exchange_bad["configuration"] = {**exchange_bad["configuration"], "edges": [dict(edge) for edge in exchange_bad["configuration"]["edges"]]}
                    exchange_bad["configuration"]["edges"][0]["inputFeatures"] += 1
                    with self.assertRaisesRegex(ValueError, "geometry"):
                        META.connected_neural_topology(topology_bad, descriptor, addresses)
                    owner_records = [index.row(row) for row in index.database.execute("SELECT id,shard,ordinal FROM records WHERE kind='owner'")]
                    native = [row for row in owner_records if row.get("sourceStateVersion") == 3]
                    self.assertEqual(len({row["nativeOwnerId"] for row in native}), len(native))
                    self.assertLess(len({row["originalNativeOwnerId"] for row in native}), len(native))
                    for row in native:
                        self.assertEqual(row["nativeOwnerId"], json.dumps([row["nativeRegionId"], row["originalNativeOwnerId"]], separators=(",", ":")))
                    bad = dict(state); bad["projections"] = [dict(state["projections"][0]), *state["projections"][1:]]
                    bad["projections"][0]["ownerId"] = json.dumps(["missing-region", "native-owner"], separators=(",", ":"))
                    with self.assertRaisesRegex(ValueError, "root component"):
                        META.connected_neural_metadata(bad)
                modules, cursor = [], None
                with patch.object(STORE.UltraStateStore, "load", side_effect=AssertionError("whole learned payload load")), \
                     patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("model constructor")), \
                     patch.object(fixture.torch, "empty", side_effect=AssertionError("tensor construction")):
                    while True:
                        query = {"entity": "cortex", "pageSize": 256, "cortex": {"entity": "modules"}}
                        if cursor: query["cursor"] = cursor
                        page = W.query_whole_brain(engine, metadata["brain_id"], query, admit=lambda *_: None)
                        modules.extend(page["cortex"]["records"])
                        cursor = page["nextCursor"]
                        if not cursor: break
                    controls = [value for value in modules if value["sourceKind"] == "cortical-control"]
                    self.assertEqual(len(controls), 3 * 6 * 20)
                    self.assertEqual(len({value["nativeOwnerId"] for value in controls}), 3)
                    self.assertTrue(all(value["sourceStateVersion"] == 3 and value["connectedOwnershipSha256"] == descriptor["sha256"] for value in controls))
                    self.assertEqual({value["nativeVectorId"] for value in modules if value["sourceKind"] == "memory-vector"}, {"actual-memory"})
                    view = W.query_whole_brain(engine, metadata["brain_id"], {"entity": "cortex",
                        "cortex": {"entity": "elements", "moduleId": controls[0]["id"]}}, admit=lambda *_: None)
                    self.assertTrue(view["cortex"]["records"])
                    self.assertTrue(all("code" in value and "value" not in value for value in view["cortex"]["records"]))
            finally:
                adapter.close()
                for store in reversed(stores): store.close()
        self.assertFalse(resources.held)


class ConnectedTopologySchemaCases(unittest.TestCase):
    """Closed metadata controls, not a new model or Complete publication."""
    def state(self):
        components = [{"regionId": region, "parentIds": ["original-parent"] if region == "only-parent" else [],
            "completeSha256": "a" * 64, "runtimeSha256": "b" * 64,
            "nativeOwnerIds": [], "qualifiedOwnerAddresses": []} for region in ("only-parent", "connections")]
        descriptor = {"format": "omni-ultra-connected-ownership", "version": 2,
            "bridgeRegionId": "connections", "components": components}
        descriptor["sha256"] = hashlib.sha256(json.dumps(descriptor, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        region = {"regionPath": ["only-parent"], "parentId": "original-parent",
            "sourceGenerationSha256": "c" * 64, "dModel": 6, "ideaDimensions": 6, "vsaDimensions": 32}
        views = [{"path": "decoder", "aliasOf": "decoder", "type": "ConnectedOmniDecoder", "configuration": {
            "type": "ConnectedOmniDecoder", "regionPath": [], "regions": [region], "oneAutoregressiveSampler": True}}]
        views.extend({"path": "decoder." + kind, "aliasOf": "decoder." + kind, "type": "RegionExchange",
            "configuration": {"type": "RegionExchange", "kind": kind, "regionPath": [], "widths": [6], "edges": []}}
            for kind in ("workspace", "cortical", "argument"))
        return {"format": "omni-ultra-native-neural-state", "version": 3, "ownerScope": "closed-schema-control",
            "revision": 0, "projections": (), "recurrences": (), "cortical": (), "activity": (),
            "views": views, "connectedOwnership": descriptor}

    def topology(self, state):
        descriptor, addresses = META.connected_neural_metadata(state)
        return META.connected_neural_topology(state, descriptor, addresses)

    def test_one_internal_parent_requires_all_three_exact_empty_exchange_families(self):
        regions, exchanges = self.topology(self.state())
        self.assertEqual(tuple(regions), (("only-parent",),))
        self.assertEqual(exchanges, [])

    def test_no_parent_is_not_a_connected_native_forest(self):
        state = self.state(); state["views"][0]["configuration"]["regions"] = []
        with self.assertRaisesRegex(ValueError, "decoder view closure"):
            self.topology(state)

    def test_duplicate_region_or_decoder_prefix_is_still_rejected(self):
        state = self.state(); config = state["views"][0]["configuration"]
        config["regions"].append(dict(config["regions"][0]))
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.topology(state)
        state = self.state(); state["views"].append(dict(state["views"][0]))
        with self.assertRaisesRegex(ValueError, "decoder view closure"):
            self.topology(state)

    def test_missing_or_nonempty_single_parent_exchange_does_not_manufacture_connections(self):
        state = self.state(); state["views"].pop()
        with self.assertRaisesRegex(ValueError, "omits an actual exchange family"):
            self.topology(state)
        state = self.state(); state["views"][1]["configuration"]["edges"] = [{}]
        with self.assertRaisesRegex(ValueError, "edge closure"):
            self.topology(state)

    def test_single_parent_malformed_width_and_sampler_are_not_coerced(self):
        state = self.state(); state["views"][1]["configuration"]["widths"] = [7]
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.topology(state)
        state = self.state(); state["views"][0]["configuration"]["regions"][0]["dModel"] = True
        with self.assertRaisesRegex(ValueError, "region geometry"):
            self.topology(state)
        state = self.state(); state["views"][0]["configuration"]["oneAutoregressiveSampler"] = False
        with self.assertRaisesRegex(ValueError, "decoder view closure"):
            self.topology(state)


if __name__ == "__main__": unittest.main()
