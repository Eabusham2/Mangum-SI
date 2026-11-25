"""File-only Stop over a private copy of a genuinely passed paused fixture.

No new model producer is run. The source's empty native frontier is explicitly
not evidence of generated chat; visible-prefix row cases are checked separately.
Failed copies and CAS generations remain for exact focused retries.
"""
from __future__ import annotations

import importlib
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import torch
import test_ultra_connected_complete as fixture


P = fixture.P
S = importlib.import_module(P + ".ultra_connected_stop")
SOURCE = os.environ.get("OMNI_ULTRA_STOP_SOURCE_ENGINE")
RETAINED = os.environ.get("OMNI_ULTRA_STOP_FIXTURE_ENGINE")


class NativeUnloadedStopCases(unittest.TestCase):
    def candidate(self):
        if not SOURCE and not RETAINED:
            self.skipTest("supply a passed retained paused Complete2 source or its private stopped-attempt copy")
        container = Path(tempfile.mkdtemp(prefix="omni-ultra-stop-proof-")).resolve()
        engine = Path(RETAINED).resolve() if RETAINED else container / "candidate/engine"
        O = fixture.O
        policy = O.ResourcePolicy(container / "policy", hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.MIB, shared_resource_owner_id="joined", shared_storage_pool_bytes=256 * O.MIB,
            reading_provider=lambda: O.ResourceReading(16 * O.GIB, 8 * O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB))
        if SOURCE:
            source = fixture.PP.stage_private_parent_source(Path(SOURCE).resolve(), engine.parent, "stop-file-proof", policy=policy)
            source.close()
        print("RETAINED_NATIVE_STOP_ENGINE=" + str(engine), flush=True)
        metadata = json.loads((engine / "brain.json").read_text())
        before = metadata
        if metadata.get("ultraMetadataPublication") is not None:
            source = fixture.PP._open_immutable_parent_source(engine, "stop-retry-original", policy=policy)
            try:
                prior = metadata["ultraMetadataPublication"]["sourceParent"]
                pointer = importlib.import_module(P + ".ultra_state_store").StatePointer.from_record(prior["pointer"])
                _store, state, _manifest = source._stage.source_store("ultra-state/host", pointer)
                before = dict(state["metadata"], ultra_state=prior)
            finally: source.close()
        return engine.parent, before, policy

    def test_actual_no_model_stop_commits_exact_prefix_and_same_owner_host_receipt_then_is_idempotent(self):
        Brain = importlib.import_module(P + ".brain").AdaptiveBrain
        with patch.object(Brain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(fixture.single.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")), \
                patch.object(fixture.single.C, "load_complete_brain", side_effect=AssertionError("model loader forbidden")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read forbidden")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG write forbidden")):
            storage, before, policy = self.candidate()
            engine = storage / "engine"
            entry = before["connected_executions"]["entries"][0]
            manifest = S.selected_stop_manifest(engine, entry, policy=policy)
            expected_prefix = manifest["presentation"]["publishedText"]
            dispatch = importlib.import_module(P + ".connected_execution").stop_unloaded_connected_execution
            result = dispatch(storage, before["brain_id"], entry["id"], policy=policy)
            selected = (engine / "brain.json").read_bytes()
            repeated = dispatch(storage, before["brain_id"], entry["id"], policy=policy)
            self.assertEqual((engine / "brain.json").read_bytes(), selected)
        after = json.loads(selected)
        self.assertTrue(result["stopped"])
        self.assertFalse(result["turnCommitted"])
        self.assertTrue(repeated["idempotentCompletion"])
        self.assertEqual(result["text"], expected_prefix)
        self.assertEqual(after["mutable_state"], before["mutable_state"])
        self.assertEqual(after["substrate"]["persistence"], before["substrate"]["persistence"])
        self.assertEqual(after["ultra_connected"], before["ultra_connected"])
        self.assertEqual(after["conversation"]["headSequence"], before["conversation"]["headSequence"] + bool(expected_prefix))
        self.assertGreater(after["ultra_state"]["pointer"]["revision"], before["ultra_state"]["pointer"]["revision"])
        self.assertEqual(after["ultraMetadataPublication"]["sourceParent"], before["ultra_state"])
        source = fixture.PP._open_immutable_parent_source(engine, "stopped-copy", policy=policy)
        try:
            files = {name for name, _path, _size, _sha in source.snapshot_files()}
            self.assertIn("ultra-state/host/" + before["ultra_state"]["pointer"]["generation"] + "/manifest.json", files)
            self.assertIn("connected-executions/" + entry["id"] + "/result.json", files)
        finally: source.close()

    def test_staged_stopped_parent_retains_exact_ancestor_and_recovers_only_its_selected_current(self):
        if not RETAINED: self.skipTest("supply the retained actual stopped Complete2 to test its private source staging")
        original = Path(RETAINED).resolve()
        metadata = json.loads((original / "brain.json").read_text())
        self.assertIsNotNone(metadata.get("ultraMetadataPublication"))
        container = Path(tempfile.mkdtemp(prefix="omni-ultra-stop-history-copy-")).resolve()
        O = fixture.O
        policy = O.ResourcePolicy(container / "policy", hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.MIB, shared_resource_owner_id=metadata["brain_id"], shared_storage_pool_bytes=256 * O.MIB,
            reading_provider=lambda: O.ResourceReading(16 * O.GIB, 8 * O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB))
        source = fixture.PP.stage_private_parent_source(original, container / "private", "stopped-history-copy", policy=policy)
        print("RETAINED_NATIVE_STOP_HISTORY_COPY=" + str(source.engine), flush=True)
        try:
            self.assertEqual(source.metadata, metadata)
            pointer = importlib.import_module(P + ".ultra_state_store").StatePointer.from_record(metadata["ultra_state"]["pointer"])
            store, _state, _manifest = source._stage.source_store("ultra-state/host", pointer)
            target = next(item for item in source._stage._stores if item.root == source.engine / "ultra-state/host")
            self.assertEqual(target.current_pointer(), pointer)
            previous = metadata["ultraMetadataPublication"]["sourceParent"]["pointer"]
            selected = importlib.import_module(P + ".ultra_state_store").StatePointer.from_record(previous)
            self.assertTrue((source.engine / "ultra-state/host" / selected.generation / "manifest.json").is_file())
            self.assertEqual(store.load(selected, lazy=True)["revision"], selected.revision)
            source.validate()
        finally: source.close()

    def test_actual_unloaded_worker_entry_uses_saved_same_brain_rcc_under_real_owner_lease(self):
        if not RETAINED: self.skipTest("supply the retained actual stopped Complete2 for the real unloaded request entry")
        import sys
        engine = Path(RETAINED).resolve()
        before = (engine / "brain.json").read_bytes()
        metadata = json.loads(before)
        entry = metadata["connected_executions"]["entries"][0]
        engine_source = str(Path(__file__).resolve().parents[2] / "engine")
        sys.path.insert(0, engine_source); self.addCleanup(sys.path.remove, engine_source)
        worker_module = importlib.import_module("worker")
        lifecycle = importlib.import_module("worker_lifecycle")
        brain = importlib.import_module("omni_core.brain")
        model = importlib.import_module("omni_core.model")
        complete = importlib.import_module("omni_core.ultra_complete_state")
        O = importlib.import_module("omni_core.offload")
        protocol = O.ResourcePolicy(engine.parent, include_accelerator_memory=False,
            shared_resource_owner_id="stdio-stop-entry-fixture")
        worker = types.SimpleNamespace(worker_role="neural", brains={}, _chat_steering={},
            _steering_lock=threading.RLock(), _brain_lease_guard=threading.RLock(), _brain_leases={})
        worker._brain_id = worker_module.Worker._brain_id
        for name in ("_storage", "_owner_lease", "_release_owner_lease"):
            setattr(worker, name, types.MethodType(getattr(worker_module.Worker, name), worker))
        worker._stdio_resource_policy = lambda: protocol
        selected = importlib.import_module("omni_core.ultra_connected_stop")
        original, observed = selected.stop_unloaded_native_connected_execution, []
        def inspect(*args, **kwargs):
            policy = kwargs["policy"]
            observed.append(policy)
            self.assertIsNot(policy, protocol)
            self.assertEqual(policy.hardware_tier, "ultra-workstation")
            self.assertEqual(policy.shared_resource_owner_id, metadata["brain_id"])
            self.assertEqual(policy.shared_storage_pool_bytes, metadata["config"].get("storage_pool_bytes", 0))
            self.assertIn(metadata["brain_id"], worker._brain_leases)
            return original(*args, **kwargs)
        with patch.object(brain.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(model.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")), \
                patch.object(complete, "load_complete_brain", side_effect=AssertionError("loader forbidden")), \
                patch.object(selected, "stop_unloaded_native_connected_execution", side_effect=inspect):
            result = lifecycle.WorkerLifecycle.stop_inherited_chat(worker, {"brainId": metadata["brain_id"],
                "storagePath": str(engine.parent), "executionId": entry["id"]})
        self.assertTrue(result["idempotentCompletion"])
        self.assertEqual(len(observed), 1)
        self.assertEqual(worker._brain_leases, {})
        self.assertEqual((engine / "brain.json").read_bytes(), before)

    def test_stopped_parent_rebind_keeps_exact_immutable_original_proof_and_no_models(self):
        if not RETAINED: self.skipTest("supply the retained actual stopped Complete2 for source-authenticated rebind")
        original = Path(RETAINED).resolve()
        raw = (original / "brain.json").read_bytes(); before = json.loads(raw)
        container = Path(tempfile.mkdtemp(prefix="omni-ultra-stopped-rebind-")).resolve()
        destination = container / "copy/engine"; destination.parent.mkdir()
        O = fixture.O
        policy = O.ResourcePolicy(container / "policy", hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.MIB, shared_resource_owner_id="stopped-copy", shared_storage_pool_bytes=256 * O.MIB,
            reading_provider=lambda: O.ResourceReading(16 * O.GIB, 8 * O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB))
        rebind = importlib.import_module(P + ".ultra_parent_rebind")
        proof = importlib.import_module(P + ".ultra_metadata_identity")
        Brain = importlib.import_module(P + ".brain").AdaptiveBrain
        with patch.object(Brain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(fixture.single.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")), \
                patch.object(fixture.single.H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("host constructor forbidden")), \
                patch.object(fixture.single.C, "load_complete_brain", side_effect=AssertionError("loader forbidden")), \
                patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG forbidden")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG forbidden")):
            receipt = rebind.stage_rebound_complete_parent(original, destination, "stopped-copy", policy=policy)
        print("RETAINED_NATIVE_STOP_REBOUND_ENGINE=" + str(destination), flush=True)
        self.assertFalse(receipt["modelConstructed"])
        after = json.loads((destination / "brain.json").read_bytes())
        fixture.single.C.validate_parent(after, "stopped-copy")
        self.assertNotIn("ultraMetadataPublication", after)
        self.assertEqual(after["mutable_state"], before["mutable_state"])
        self.assertEqual(after["substrate"], before["substrate"])
        self.assertEqual(after["nativeIdentity"], before["nativeIdentity"])
        references = proof.validate_metadata_identity_provenance(after)["proofs"]
        self.assertEqual(len(references), 1)
        selected = references[0]
        self.assertEqual(selected["sourceMetadataSha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(selected["sourceParent"], before["ultra_state"])
        self.assertEqual((destination / selected["enginePath"] / "brain.json").read_bytes(), raw)
        self.assertEqual((original / "brain.json").read_bytes(), raw)
        cap = fixture.PP._open_immutable_parent_source(destination, "rebound-stop-proof", policy=policy)
        try:
            self.assertEqual(len(cap._proof_copies), 1)
            proof.validate_proof_source(after, selected, cap._proof_copies[0])
            self.assertTrue(any(name.startswith(selected["enginePath"] + "/ultra-state/host/")
                for name, _path, _size, _digest in cap.snapshot_files()))
            with proof.MetadataIdentityProofBoundary(destination, after, resources=cap._stage.resources, retain=cap._stage.retain) as boundary:
                with patch.object(policy, "reserve_ram", side_effect=AssertionError("final proof validation must not admit")):
                    boundary.validate()
        finally: cap.close()


if __name__ == "__main__": unittest.main()
