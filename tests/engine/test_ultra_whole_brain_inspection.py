"""Actual tiny Store2/native map windows, without an app brain constructor."""
import importlib
import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_ultra_complete_state as fixture

W = importlib.import_module(fixture.PACKAGE + ".whole_brain_inspection")
CAT = importlib.import_module(fixture.PACKAGE + ".ultra_whole_brain_catalog")
UI = importlib.import_module(fixture.PACKAGE + ".ultra_cortical_inspection")
RES = importlib.import_module(fixture.PACKAGE + ".inspection_resources")
STORE = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")


class UltraWholeBrainCases(unittest.TestCase):
    setUp = fixture.CompleteStateCases.setUp
    source = fixture.CompleteStateCases.source
    metadata = fixture.CompleteStateCases.metadata

    def test_actual_global_cas_refuses_late_child_byte_mutation_and_keeps_prior_parent(self):
        self.owner.save_checkpoint()
        prior = (self.engine / "brain.json").read_bytes()
        original = self.owner.host_store.save
        changed = []
        def save(state, revision, *, validate_source=None):
            def validate():
                if not changed:
                    pointer = state["neural"]
                    root = self.engine / "ultra-state/neural" / pointer["generation"]
                    manifest = json.loads((root / "manifest.json").read_text())
                    item = next(item for item in manifest["blobs"] if item["size"])
                    path = root / "blobs" / (item["sha256"] + ".bin")
                    with path.open("r+b") as output:
                        first = output.read(1); output.seek(0); output.write(bytes([first[0] ^ 1]))
                    changed.append(path)
                validate_source()
            return original(state, revision, validate_source=validate)
        with patch.object(self.owner.host_store, "save", save):
            with self.assertRaisesRegex(ValueError, "saved child file changed"):
                self.owner.save_checkpoint()
        self.assertTrue(changed); self.assertEqual((self.engine / "brain.json").read_bytes(), prior)
        self.assertFalse(self.owner._committed)

    def test_persisted_catalog_rebind_preserves_learned_owner_ids_and_exact_child_generations(self):
        self.owner.save_checkpoint()
        original = json.loads((self.engine / "brain.json").read_text())
        destination = self.root / "catalog-rebind-stage"; destination.mkdir()
        for role in ("neural", "memory"):
            shutil.copytree(self.engine / "ultra-state" / role, destination / "ultra-state" / role)
        rebased = json.loads(json.dumps(original)); rebased["brain_id"] = "new-runtime-identity"; rebased.pop("ultra_state")
        before = (self.engine / "brain.json").read_bytes()
        with patch.object(STORE.UltraStateStore, "load", side_effect=AssertionError("learned owner load")), \
             patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("model constructor")):
            pointer = CAT.rebuild_persisted_ultra_whole_brain_catalog(self.engine, destination, rebased,
                resources=self.host.resources)
        self.assertEqual(pointer["binding"]["nativeSource"], original["whole_brain_catalog"]["binding"]["nativeSource"])
        self.assertEqual(pointer["brainId"], "new-runtime-identity")
        self.assertNotEqual(pointer["tailSha256"], original["whole_brain_catalog"]["tailSha256"])
        self.assertEqual(pointer["counts"], original["whole_brain_catalog"]["counts"])
        rebased["whole_brain_catalog"] = pointer
        for engine, metadata in ((self.engine, original), (destination, rebased)):
            with CAT.native_source(engine, metadata, lambda *_: None) as (_source, index, _pointer):
                rows = [index.row(row) for row in index.database.execute("SELECT id,shard,ordinal FROM records WHERE kind='owner' ORDER BY id")]
            ids = {row["nativeOwnerId"] for row in rows}
            if engine == self.engine: original_ids = ids
            else: self.assertEqual(ids, original_ids)
        self.assertEqual((self.engine / "brain.json").read_bytes(), before)
        rebased["mutable_state"]["pointer"]["revision"] += 1
        with self.assertRaisesRegex(ValueError, "cannot replace learned"):
            CAT.rebuild_persisted_ultra_whole_brain_catalog(self.engine, destination, rebased, resources=self.host.resources)

    def test_actual_catalog_contacts_controls_cursors_and_range_tamper_are_load_free(self):
        memory = self.brain.memory
        memory.neurons["second"] = {"id": "second", "region": "visual", "label": "Actual second idea", "activation": .7, "exposures": 2}
        memory.neuron_vectors["second"] = fixture.torch.ones(16)
        memory.neurons["assembly-a"] = {"id": "assembly-a", "region": "assembly", "label": "Actual shared assembly row", "activation": 0., "exposures": 1}
        memory.neuron_vectors["assembly-a"] = fixture.torch.ones(16)
        memory.assemblies.append({"id": "assembly-a", "assembly_neuron_id": "assembly-a", "kind": "knowledge",
            "source": "fixture", "source_label": "Actual assembly", "neuron_ids": ["original-neuron", "second"], "child_assembly_ids": []})
        memory.assembly_vectors.link("assembly-a")
        for ordinal, sign, strength in ((0, 1, 26), (1, -1, 25)):
            identity = "first>second" + ("#contact=1" if ordinal else "")
            memory.synapses[identity] = dict(id=identity, source_id="original-neuron", target_id="second", kind="associates",
                effective_weight=sign, connection_strength=strength, uses=2, stability=.2, eligibility=.1, plasticity=1., last_updated_at=4.)
        self.owner.save_checkpoint()
        admitted = []
        admit = lambda size, label: admitted.append((size, label))
        metadata = json.loads((self.engine / "brain.json").read_text())
        pointer = metadata["whole_brain_catalog"]
        self.assertEqual(pointer["binding"]["coreGeneration"], metadata["mutable_state"]["pointer"]["manifestSha256"])
        self.assertEqual(pointer["binding"]["substrateGeneration"], metadata["substrate"]["persistence"]["pointer"]["manifestSha256"])
        self.assertEqual(pointer["counts"]["bridges"], 36)
        self.assertGreaterEqual(pointer["counts"]["regions"], 7)
        with patch.object(STORE.UltraStateStore, "load", side_effect=AssertionError("whole native payload load")), \
             patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor")), \
             patch.object(fixture.torch, "empty", side_effect=AssertionError("tensor construction")):
            overview = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "catalog", "pageSize": 64}, admit=admit)
            self.assertEqual(len([record for record in overview["records"] if record["kind"] == "bridge"]), 36)
            self.assertEqual(len([record for record in overview["records"] if record.get("regionKind") == "ultra-cortical-role"]), 6)
            modules = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "cortex", "pageSize": 256, "cortex": {"entity": "modules"}}, admit=admit)
            self.assertEqual(modules["cortex"]["source"], "committed-ultra-store2-cortex")
            controls = [module for module in modules["cortex"]["records"] if module["field"] == "control"]
            self.assertEqual(len(controls), 6 * 20)
            self.assertEqual(len(set(module["controlFamily"] for module in controls)), 20)
            self.assertTrue(all(module["encoding"] == "signed26-neuron-control" for module in controls))
            vectors = [module for module in modules["cortex"]["records"] if module["sourceKind"] == "memory-vector"]
            self.assertEqual({module["nativeVectorId"] for module in vectors}, {"original-neuron", "second", "assembly-a"})
            self.assertTrue(all(module["role"] == "ultra-memory" and module["sourceComponent"] == "memory" and module["sourceManifestSha256"] == metadata["substrate"]["persistence"]["pointer"]["manifestSha256"] for module in vectors))
            vector = vectors[0]
            view = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "cortex", "pageSize": 3, "cortex": {"entity": "elements", "moduleId": vector["id"]}}, admit=admit)
            self.assertEqual(view["cortex"]["returned"], 3)
            self.assertTrue(all(record["value"] == 1 and 1 <= record["strength"] <= 26 for record in view["cortex"]["records"]))
            self.assertTrue(all("tensorKey" not in anchor for anchor in modules["anchors"] if anchor["kind"] == "inspection"))
            control = controls[0]
            elements = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "cortex", "cortex": {"entity": "elements", "moduleId": control["id"]}}, admit=admit)
            self.assertTrue(elements["cortex"]["integrity"]["selectedControlCodesValidated"])
            self.assertTrue(all("code" in row and "value" not in row for row in elements["cortex"]["records"]))
            self.assertTrue(any(anchor.get("nativeOwnerId") == control["nativeOwnerId"] for anchor in elements["anchors"]))
            module = next(module for module in modules["cortex"]["records"] if module["field"] == "weight" and module["sourceKind"] != "memory-vector")
            weights = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "cortex", "pageSize": 1, "cortex": {"entity": "elements", "moduleId": module["id"]}}, admit=admit)
            self.assertFalse(weights["cortex"]["integrity"]["wholeRolePayloadScanned"])
            self.assertTrue(all(1 <= row["strength"] <= 26 for row in weights["cortex"]["records"]))
            if weights["hasMore"]:
                with self.assertRaisesRegex(ValueError, "generation/query changed"):
                    W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "cortex", "pageSize": 1, "cursor": weights["nextCursor"], "cortex": {"entity": "elements", "moduleId": control["id"]}}, admit=admit)
            contacts = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "substrate", "pageSize": 1, "substrate": {"entity": "synapses", "zoom": 1.}}, admit=admit)
            self.assertEqual(contacts["substrate"]["synapses"][0]["connectionStrength"], 26)
            self.assertEqual({row["id"] for row in contacts["substrate"]["neurons"]}, {"original-neuron", "second"})
            second = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "substrate", "pageSize": 1, "cursor": contacts["nextCursor"], "substrate": {"entity": "synapses", "zoom": 1.}}, admit=admit)
            self.assertEqual(second["substrate"]["synapses"][0]["connectionStrength"], 25)
            self.assertEqual(second["substrate"]["synapses"][0]["effectiveContribution"], -25)
            self.assertFalse(second["hasMore"])
            aggregate = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "substrate", "substrate": {"entity": "synapses", "zoom": .3}}, admit=admit)
            self.assertEqual(aggregate["substrate"]["clusters"][0]["effectiveWeights"], {"negative": 1, "zero": 0, "positive": 1})
            self.assertEqual(len(aggregate["substrate"]["clusterAnchors"]), 2)
            members = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "substrate", "pageSize": 1,
                "substrate": {"entity": "assemblies", "zoom": 1., "membersOf": "assembly-a"}}, admit=admit)
            self.assertEqual(members["substrate"]["membershipPage"]["members"][0]["memberId"], "original-neuron")
            self.assertEqual(members["sparseAliases"], [{"assemblyId": "assembly-a", "neuronId": "assembly-a", "evidence": "actual-assembly_neuron_id"}])
            last_members = W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "substrate", "pageSize": 1, "cursor": members["nextCursor"],
                "substrate": {"entity": "assemblies", "zoom": 1., "membersOf": "assembly-a"}}, admit=admit)
            self.assertEqual(last_members["substrate"]["membershipPage"]["members"][0]["memberId"], "second")
            self.assertFalse(last_members["hasMore"])
            with RES.inspection_resources(admit), CAT.native_source(self.engine, metadata, admit) as (source, index, _):
                raw = json.loads(index.database.execute("SELECT body FROM native_modules WHERE id=?", (module["id"],)).fetchone()[0])
                lane = raw["source"]["streams"]["strengths"][0]
                blob = source.blobs[("neural", lane["blob"])]
                path = self.engine / CAT._relative(source.binding, blob)
            original = path.read_bytes()
            with path.open("r+b") as output: output.write(bytes([original[0] ^ 1]))
            try:
                with self.assertRaisesRegex(ValueError, "range checksum"):
                    W.query_whole_brain(self.engine, self.brain.brain_id, {"entity": "cortex", "cortex": {"entity": "elements", "moduleId": module["id"]}}, admit=admit)
            finally:
                with path.open("r+b") as output: output.write(original)
        self.assertTrue(admitted)


class _Lease:
    def __init__(self, resources, kind, size, purpose):
        self.resources, self.kind, self.size, self.purpose = resources, kind, size, purpose
        self.path, self.released = None, False; resources.held[id(self)] = self
    def bind_path(self, path):
        if self.resources.fail_bind and self.resources.fail_bind in self.purpose:
            self.resources.fail_bind = None; raise RuntimeError("injected bind refusal")
        self.path = Path(path)
    def commit(self, *, path, retain_open_backing=False):
        if not Path(path).is_file() or Path(path).is_symlink(): raise AssertionError("non-file disk commit")
        self.path = Path(path)
    def release(self):
        if self.resources.fail_release and self.resources.fail_release in self.purpose:
            self.resources.fail_release = None; raise RuntimeError("injected atomic release refusal")
        self.resources.held.pop(id(self), None); self.released = True


class _Resources:
    def __init__(self): self.held, self.fail_bind, self.fail_release = {}, None, None
    def reserve_ram(self, size, purpose): return _Lease(self, "ram", size, purpose)
    def reserve_spill(self, size, purpose): return _Lease(self, "spill", size, purpose)


class NativeCatalogCustodyCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultra-catalog-custody-"); self.addCleanup(self.temp.cleanup)
        self.engine, self.resources, self.retained = Path(self.temp.name), _Resources(), []
    def retain(self, owner, *, method): self.retained.append((owner, method))
    def test_constructor_and_shard_bind_refusal_retire_only_exact_created_files(self):
        self.resources.fail_bind = "index creation"
        with self.assertRaisesRegex(RuntimeError, "bind refusal"): CAT._Build(self.engine, self.resources, self.retain)
        self.assertEqual(self.resources.held, {})
        self.assertEqual(list(self.engine.rglob(".ultra-*")), [])
        build = CAT._Build(self.engine, self.resources, self.retain)
        self.resources.fail_bind = "shard publication"
        with self.assertRaisesRegex(RuntimeError, "bind refusal"):
            build.shard({"format": "fixture", "records": []}, lambda *_: None)
        build.close()
        self.assertEqual(self.resources.held, {})
        self.assertEqual(list(self.engine.rglob(".ultra-*")), [])
    def test_metadata_escrow_release_failure_keeps_explicit_retryable_custody(self):
        scratch = CAT._Scratch(self.resources, self.retain); scratch.admit(65536, "fixture metadata")
        self.resources.fail_release = "fixture metadata"
        with self.assertRaises(CAT.UltraCatalogCleanupError) as caught: scratch.close()
        self.assertIs(caught.exception.retirement_owner, scratch); self.assertFalse(caught.exception.committed)
        self.assertTrue(self.resources.held); self.assertEqual(self.retained, [(scratch, "close")])
        scratch.close(); self.assertEqual(self.resources.held, {})
    def test_published_index_release_refusal_does_not_claim_brain_commit_or_remove_evidence(self):
        build = CAT._Build(self.engine, self.resources, self.retain)
        self.resources.fail_release = "index creation"
        with self.assertRaises(CAT.UltraCatalogCleanupError) as caught: build.finish()
        self.assertIs(caught.exception.retirement_owner, build)
        self.assertTrue(caught.exception.derived_published); self.assertFalse(caught.exception.committed)
        canonical = list((self.engine / "whole-brain-catalog/index").glob("*.sqlite3"))
        self.assertEqual(len(canonical), 1); self.assertTrue(canonical[0].read_bytes().startswith(b"SQLite format 3"))
        self.assertTrue(self.resources.held); build.close(); self.assertEqual(self.resources.held, {})
        self.assertTrue(canonical[0].exists()); self.assertEqual(list(self.engine.rglob(".ultra-*")), [])
    def test_held_verified_file_guard_detects_late_raw_mutation_and_expires_without_payload_rehash(self):
        relative = "ultra-state/neural/OWNER.json"; path = self.engine / relative
        path.parent.mkdir(parents=True); path.write_bytes(b'{"format":"fixture"}')
        guard = CAT._SourceGuard(self.engine, self.resources, self.retain)
        with guard:
            guard.prepare(relative)
            CAT.read_owned_json(self.engine, relative, admit=lambda *_: None,
                expected_sha=hashlib.sha256(path.read_bytes()).hexdigest(), _verified_source=guard)
            guard.seal()
            with patch.object(hashlib, "sha256", side_effect=AssertionError("final whole-payload hash")):
                guard.validate()
                with path.open("r+b") as output: output.write(b"X")
                with self.assertRaisesRegex(ValueError, "changed after its exact SHA"): guard.validate()
        self.assertEqual(self.resources.held, {})
        with self.assertRaisesRegex(RuntimeError, "active owner"): guard.validate()


if __name__ == "__main__": unittest.main()
