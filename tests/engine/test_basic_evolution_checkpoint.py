"""Actual tiny MSS/file transactions; no full brain construction or inference."""
from contextlib import ExitStack
import copy
import ctypes
import mmap
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import checkpoint_file_cache as file_cache
from omni_core.acceleration import acceleration_scope
from omni_core.basic_evolution_checkpoint import (
    basic_bundle_checksum, evolution_tensor_files, install_basic_checkpoint,
    selected_basic_checkpoint,
)
from omni_core.basic_native_architecture import basic_constructor_plan_from_shape, basic_native_architecture_sha256
from omni_core.brain import AdaptiveBrain
from omni_core.model import OmniDecoder
from omni_core.offload import ResourcePolicy, MutableStateStore, DurableReplayBuffer, MIB
from omni_core.persistence import atomic_write_json, read_json, snapshot_files
from omni_core.evolution import _bundle_checksum, _architecture_signature, _architecture_compatible, _diff_checksum, _tensor_resources


def descriptor():
    shape = {"dModel": 8, "layers": 1, "feedForward": 16, "nHeads": 1, "vsaDimensions": 16,
        "routerNeurons": 4, "modalityChannels": 2, "imageSize": 8, "audioSamples": 16, "videoFrames": 2,
        "workingMemoryItems": 8, "workspaceLatents": 8, "vocabSize": 261, "liquidMode": "cfc",
        "maxSequenceLength": 32, "liquidSteps": 1}
    value = {"format": "omni-main-selected-native-architecture", "formatVersion": 6, "architecture": "OmniCortex",
        "architectureChoice": "basic", "hardwareTier": "personal", "externalPretrainedWeights": False,
        "shape": shape, "constructorPlan": basic_constructor_plan_from_shape(shape), "sizing": {},
        "qualityEvidence": "unmeasured-native-quality-deferred", "runtimeProfile": "native-basic-radix3-g128-f16-v1"}
    value["sha256"] = basic_native_architecture_sha256(value)
    return value


class BasicEvolutionCheckpointFiles(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-basic-evolution-files-")))
        for model in (AdaptiveBrain, OmniDecoder):
            self.stack.enter_context(patch.object(model, "__init__", side_effect=AssertionError("No whole brain permitted")))
        self.engine = self.root / "live" / "engine"; self.engine.mkdir(parents=True)
        self.policy = ResourcePolicy(self.engine, ram_reserve_bytes=MIB, disk_reserve_bytes=0,
            shared_resource_owner_id="basic-evolution-files", shared_storage_pool_bytes=64 * MIB)
        self.architecture = descriptor()
        self.metadata = {"brain_id": "basic-evolution-files", "config": {"native_architecture": self.architecture},
            "basicNativeDomain": {"fixture": "file-only-component", "sequence": 0},
            "basicBirth": {"sourceId": "basic-evolution-files"}, "substrate": {}}
        self.save(self.engine, 0)

    def save(self, engine, value, *, core_bytes=1):
        engine.mkdir(parents=True, exist_ok=True)
        metadata = copy.deepcopy(self.metadata)
        metadata["basicNativeDomain"]["sequence"] = value
        store = MutableStateStore(engine / "state", metadata["brain_id"], self.policy)
        replay = DurableReplayBuffer(engine / "state" / "replay.sqlite3", self.policy)
        pointer = store.stage_generation(core={"decoder.fixture._basic_codes": torch.full((core_bytes,), value, dtype=torch.uint8)},
            plasticity={"state.fixture": torch.tensor([7], dtype=torch.int64)}, optimizer_state={}, replay=replay,
            metadata={"basicNativeDomain": metadata["basicNativeDomain"], "parameterChecksum": str(value) * 64})
        store.publish(pointer); metadata["mutable_state"] = pointer
        atomic_write_json(engine / "brain.json", metadata)
        return metadata

    def candidate(self):
        destination = self.engine / "candidates" / ("a" * 32) / "model" / "engine"
        snapshot_files(self.engine, destination, resource_policy=self.policy)
        self.save(destination, 1)
        return destination

    def test_resolves_real_mss_roles_without_legacy_aliases(self):
        self.assertFalse((self.engine / "core.safetensors").exists())
        self.assertFalse((self.engine / "plasticity.safetensors").exists())
        selected = selected_basic_checkpoint(self.engine, policy=self.policy)
        files = evolution_tensor_files(self.engine)
        self.assertEqual(files[0][0], selected["roles"]["core"])
        self.assertEqual(_bundle_checksum(self.engine), basic_bundle_checksum(self.engine))
        signature = _architecture_signature(self.engine)
        self.assertEqual(signature["nativeFormat"], "basic-ternary")
        self.assertIn("core:decoder.fixture._basic_codes", signature["tensorInventory"])

    def test_patch_diff_and_architecture_use_selected_native_bytes(self):
        candidate = self.candidate()
        self.assertNotEqual(_bundle_checksum(self.engine), _bundle_checksum(candidate))
        self.assertTrue(_architecture_compatible(_architecture_signature(self.engine), _architecture_signature(candidate), None))
        digest, difference = _diff_checksum(self.engine, candidate)
        self.assertEqual(len(digest), 64); self.assertGreater(difference, 0)
        self.assertFalse(_architecture_compatible(_architecture_signature(self.engine), _architecture_signature(candidate), {"mutation": "grow-depth", "addLayers": 1}))

    def test_install_and_rollback_are_root_last_and_keep_old_blobs(self):
        stable = self.root / "stable"; snapshot_files(self.engine, stable, resource_policy=self.policy)
        before = selected_basic_checkpoint(self.engine, policy=self.policy)
        old_blob = before["roles"]["core"]; old_bytes = old_blob.read_bytes()
        replay_stat = (self.engine / "state/replay.sqlite3").stat()
        candidate = self.candidate(); candidate_checksum = basic_bundle_checksum(candidate)
        install_basic_checkpoint(candidate, self.engine, policy=self.policy)
        self.assertEqual(basic_bundle_checksum(self.engine), candidate_checksum)
        self.assertEqual(old_blob.read_bytes(), old_bytes)
        self.assertEqual((self.engine / "state/replay.sqlite3").stat().st_ino, replay_stat.st_ino)
        install_basic_checkpoint(stable, self.engine, policy=self.policy)
        self.assertEqual(basic_bundle_checksum(self.engine), basic_bundle_checksum(stable))
        self.assertEqual(_bundle_checksum(self.engine), _bundle_checksum(stable))

    @unittest.skipUnless(file_cache._APPLE_ARM64 and sys.version_info[:3] == (3, 11, 9),
                         "requires the qualified Darwin cache hint")
    def test_acceleration_only_changes_cache_hint_not_selected_candidate_or_replay(self):
        enabled = self.root / "on"
        snapshot_files(self.engine, enabled, resource_policy=self.policy)
        candidate = self.candidate()
        self.save(candidate, 2, core_bytes=8 * MIB + 17)
        checksum = basic_bundle_checksum(candidate)
        selected = selected_basic_checkpoint(candidate, policy=self.policy)
        for destination, acceleration in ((enabled, True), (self.engine, False)):
            with self.subTest(acceleration=acceleration):
                old_replay = (destination / "state/replay.sqlite3").stat()
                with patch.object(sys, "frozen", True, create=True), acceleration_scope(acceleration), \
                        patch.object(file_cache, "_drop_positional", return_value=False) as drop:
                    install_basic_checkpoint(candidate, destination, policy=self.policy)
                self.assertEqual(drop.call_count, int(acceleration))
                self.assertEqual(basic_bundle_checksum(destination), checksum)
                self.assertEqual(selected_basic_checkpoint(destination, policy=self.policy)["generation"], selected["generation"])
                self.assertEqual((destination / "state/replay.sqlite3").stat().st_ino, old_replay.st_ino)
        self.assertEqual((enabled / "brain.json").read_bytes(), (self.engine / "brain.json").read_bytes())

    @unittest.skipUnless(file_cache._APPLE_ARM64 and sys.version_info[:3] == (3, 11, 9),
                         "requires the qualified Darwin cache hint")
    def test_install_drops_only_private_completed_shard_pages(self):
        candidate = self.candidate()
        self.save(candidate, 2, core_bytes=8 * MIB + 17)
        original = selected_basic_checkpoint(candidate, policy=self.policy)["roles"]["core"]
        committed = self.engine / original.relative_to(candidate)
        root_before = (self.engine / "brain.json").read_bytes()
        system, map_file, _, unmap = file_cache._native()
        mincore = system.mincore
        mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
        mincore.restype = ctypes.c_int

        def residency(fd, size):
            base = map_file(None, size, 0, mmap.MAP_SHARED, fd, 0)
            self.assertNotIn(base, (None, file_cache._MAP_FAILED))
            try:
                n = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
                bits = (ctypes.c_ubyte * n)()
                self.assertEqual(mincore(base, size, bits), 0)
                return sum(value & 1 for value in bits)
            finally:
                self.assertEqual(unmap(base, size), 0)

        reports = []
        actual = file_cache._drop_positional
        def observe(fd, size):
            self.assertTrue(committed.is_file(), "drop must follow the durable destination copy")
            self.assertEqual((self.engine / "brain.json").read_bytes(), root_before)
            info = os.fstat(fd)
            self.assertNotEqual(info.st_ino, original.stat().st_ino)
            self.assertNotEqual(info.st_ino, committed.stat().st_ino)
            position = os.lseek(fd, 0, os.SEEK_CUR)
            before = residency(fd, size)
            success = actual(fd, size)
            after = residency(fd, size)
            self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), position)
            self.assertEqual(file_cache._file_identity(os.fstat(fd)), file_cache._file_identity(info))
            reports.append((before, after, success))
            return success

        with patch.object(sys, "frozen", True, create=True), patch.object(file_cache, "_drop_positional", observe):
            install_basic_checkpoint(candidate, self.engine, policy=self.policy)
            self.assertEqual(len(reports), 1)
            self.assertGreater(reports[0][0], 0)
            self.assertLess(reports[0][1], reports[0][0])
            self.assertTrue(reports[0][2])
            install_basic_checkpoint(candidate, self.engine, policy=self.policy)
            self.assertEqual(len(reports), 1, "an existing equal destination is not a new copy")
        self.assertEqual(original.read_bytes(), committed.read_bytes())
        self.assertEqual(basic_bundle_checksum(candidate), basic_bundle_checksum(self.engine))
        self.disk_cache_evidence = dict(bytes=committed.stat().st_size, pageBytes=mmap.PAGESIZE,
            residentPagesBefore=reports[0][0], residentPagesAfter=reports[0][1])

    @unittest.skipUnless(file_cache._APPLE_ARM64 and sys.version_info[:3] == (3, 11, 9),
                         "requires the qualified Darwin cache hint")
    def test_linked_or_replaced_private_shard_is_not_dropped(self):
        root = self.root / "issued-stage"
        root.mkdir(mode=0o700)
        leaf = root / "engine" / "state" / "blobs" / ("a" * 64 + ".safetensors")
        leaf.parent.mkdir(parents=True)
        with leaf.open("xb") as stream:
            stream.truncate(8 * MIB)
        alias = self.root / "sharing"
        with patch.object(sys, "frozen", True, create=True), patch.object(file_cache, "_drop_positional") as drop:
            stamp = file_cache.private_stage_identity(root)
            os.link(leaf, alias)
            with file_cache.hold_private_copied_shard(root, stamp, leaf) as shard:
                self.assertIsNone(shard)
            alias.unlink()
            with file_cache.hold_private_copied_shard(root, stamp, leaf) as shard:
                self.assertIsNotNone(shard)
                leaf.rename(alias)
                with leaf.open("xb") as stream:
                    stream.truncate(8 * MIB)
                self.assertFalse(shard.completed_copy())
            drop.assert_not_called()

    @unittest.skipUnless(file_cache._APPLE_ARM64 and sys.version_info[:3] == (3, 11, 9),
                         "requires the qualified Darwin cache hint")
    def test_unfinished_copy_never_hints_and_native_refusal_keeps_selection(self):
        candidate = self.candidate()
        self.save(candidate, 2, core_bytes=8 * MIB + 17)
        source = selected_basic_checkpoint(candidate, policy=self.policy)["roles"]["core"]
        destination = self.engine / source.relative_to(candidate)
        root_before = (self.engine / "brain.json").read_bytes()
        stop = InterruptedError("original Stop before the immutable checkpoint link")
        link = os.link
        def interrupt(original, target, *args, **kwargs):
            if target == destination:
                raise stop
            return link(original, target, *args, **kwargs)
        with patch.object(sys, "frozen", True, create=True), patch.object(os, "link", interrupt), \
                patch.object(file_cache, "_drop_positional") as drop:
            with self.assertRaises(InterruptedError) as caught:
                install_basic_checkpoint(candidate, self.engine, policy=self.policy)
            self.assertIs(caught.exception, stop)
            drop.assert_not_called()
        self.assertEqual((self.engine / "brain.json").read_bytes(), root_before)
        self.assertFalse(destination.exists())
        with patch.object(sys, "frozen", True, create=True), \
                patch.object(file_cache, "_drop_positional", return_value=False) as drop:
            install_basic_checkpoint(candidate, self.engine, policy=self.policy)
            drop.assert_called_once()
        self.assertEqual(source.read_bytes(), destination.read_bytes())
        self.assertEqual(basic_bundle_checksum(candidate), basic_bundle_checksum(self.engine))

    def test_failed_publication_leaves_original_root_and_mss_readable(self):
        candidate = self.candidate(); original = (self.engine / "brain.json").read_bytes()
        from omni_core import basic_evolution_checkpoint as module
        write = module._replace_alias
        def refuse(source, destination, expected):
            if destination == self.engine / "brain.json": raise OSError("controlled Root publish refusal")
            return write(source, destination, expected)
        with patch.object(module, "_replace_alias", side_effect=refuse):
            with self.assertRaisesRegex(OSError, "publish refusal"):
                install_basic_checkpoint(candidate, self.engine, policy=self.policy)
        self.assertEqual((self.engine / "brain.json").read_bytes(), original)
        self.assertEqual(selected_basic_checkpoint(self.engine)["metadata"]["basicNativeDomain"]["sequence"], 0)

    def test_basic_interrupted_candidate_recovers_without_constructing_a_brain(self):
        candidate = self.candidate(); directory = candidate.parent.parent
        snapshot_files(self.engine, directory / "stable", resource_policy=self.policy)
        atomic_write_json(directory / "candidate.json", {"id": directory.name, "kind": "neural-evolution",
            "nativeFormat": "basic-ternary", "candidateType": "weights", "status": "promoting"})
        install_basic_checkpoint(candidate, self.engine, policy=self.policy)
        result = AdaptiveBrain._recover_interrupted_candidates(self.engine, basic_only=True)
        self.assertEqual(len(result), 1); self.assertTrue(result[0]["stableCheckpointRestored"])
        self.assertEqual(selected_basic_checkpoint(self.engine)["metadata"]["basicNativeDomain"]["sequence"], 0)

    def test_source_role_tampering_is_rejected_before_installation(self):
        candidate = self.candidate(); selected = selected_basic_checkpoint(candidate)
        source = selected["roles"]["core"]
        with source.open("r+b") as stream: stream.seek(-1, 2); stream.write(b"x")
        original = (self.engine / "brain.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "checksum"):
            install_basic_checkpoint(candidate, self.engine, policy=self.policy)
        self.assertEqual((self.engine / "brain.json").read_bytes(), original)

    def test_different_owner_and_architecture_are_not_convertible(self):
        candidate = self.candidate(); metadata = read_json(candidate / "brain.json")
        metadata["brain_id"] = "other-brain"; atomic_write_json(candidate / "brain.json", metadata)
        with self.assertRaisesRegex(ValueError, "owner or architecture"):
            install_basic_checkpoint(candidate, self.engine, policy=self.policy)

    def test_resources_count_selected_roles_without_requiring_float_aliases(self):
        resources = _tensor_resources(self.engine)
        self.assertEqual(resources["tensorCount"], 2)
        self.assertEqual(resources["tensorBytes"], 9)
        self.assertGreater(resources["checkpointBytes"], resources["tensorBytes"])

    def test_conflicting_immutable_destination_is_not_overwritten(self):
        candidate = self.candidate(); selected = selected_basic_checkpoint(candidate)
        source = selected["roles"]["core"]
        target = self.engine / source.relative_to(candidate)
        target.write_bytes(b"owned conflict")
        original = (self.engine / "brain.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "conflicts with an existing immutable"):
            install_basic_checkpoint(candidate, self.engine, policy=self.policy)
        self.assertEqual(target.read_bytes(), b"owned conflict")
        self.assertEqual((self.engine / "brain.json").read_bytes(), original)


if __name__ == "__main__": unittest.main()
