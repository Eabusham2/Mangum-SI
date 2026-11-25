"""NEW Stage1 numeric owner/strict-I/O components, NOT fullMerge/Brain.Load.

Actual typed NativeRegion/OmniDecoder objects use the shared decoder source
initializer and issued Standard regional factory. The small root is an
operator-harness registered graph, not a factory replacement or Source grant.
No full Brain/Decoder __init__, public create/load, sampler or training runs.
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import connected_regions as R, full_merge as G, standard_native_factory as F, standard_sensory as S
from omni_core import standard_native_architecture as A
from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, load_module_bounded
from omni_core.config import OmniConfig
from omni_core.modalities import ModalityHub
from omni_core.native_core_paging import NativeCorePager
from omni_core.persistence import tensor_checksum
from omni_core.shared_resource_ledger import SharedResourceLedger


def sha(value): return hashlib.sha256(value).hexdigest()


def config(seed=7, *, standard=True):
    shape = {"dModel": 4, "layers": 1, "feedForward": 8, "nHeads": 1, "vsaDimensions": 16,
        "routerNeurons": 2, "modalityChannels": 2, "imageSize": 8, "audioSamples": 4, "videoFrames": 2,
        "workingMemoryItems": 8, "workspaceLatents": 8, "vocabSize": 261, "liquidMode": "cfc"}
    descriptor = A.make_standard_native_architecture(shape, "micro", {"routerStorageLayout": "block-sparse-v1"}) if standard else None
    result = OmniConfig.micro(seed=seed, max_seq_len=8, d_model=4, idea_dim=4, n_heads=1, n_layers=1, d_ff=8,
        vsa_dim=16, router_neurons=2, working_memory_slots=8, memory_resident_items=8,
        modality_channels=2, image_size=8, audio_samples=4, video_frames=2, vocab_size=261,
        liquid_mode="cfc", native_architecture=descriptor)
    result.validate()
    return result


class StandardConnectedAttachmentCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        for name in ("create", "load", "chat", "learn_experience"):
            self.stack.enter_context(patch.object(B.AdaptiveBrain, name, side_effect=AssertionError("no public brain/model workflow")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "generate", side_effect=AssertionError("no sampler")))
        self.root = Path(tempfile.mkdtemp(prefix="std-connected-components-")).resolve()
        self.retain_scratch = False
        self.stack.callback(self.close_scratch)
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="micro", execution_device="cpu",
            ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB, shared_resource_owner_id="std-connected-component",
            shared_storage_pool_bytes=64 * O.MIB, shared_ledger=self.ledger)
        self.policy._adaptive_disk_reserve = lambda _total: O.GIB  # only this fixture; actual statfs remains real
        self.pager = NativeCorePager(self.root / "native", cpu_hot_bytes=O.MIB,
            reserve_disk=self.policy.require_disk, resource_policy=self.policy)
        self.stack.callback(self.close_pager)
        self.graphs, self.leaves = [], []
        self.stack.callback(self.retire)

    def close_scratch(self):
        if self.retain_scratch:
            print("STANDARD_RETAINED_UNKNOWN_SCRATCH " + str(self.root))
            return
        shutil.rmtree(self.root)  # only this explicit mkdtemp-owned component directory

    def close_pager(self):
        if not self.retain_scratch: self.pager.close()

    def limits(self):
        self.assertIsNone(self.policy.reading_provider)
        self.assertLessEqual(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 512 * O.MIB)
        physical = sum(path.stat().st_blocks * 512 for path in self.root.rglob("*") if path.is_file())
        self.assertLessEqual(physical, 64 * O.MIB)
        disk = os.statvfs(self.root)
        self.assertGreater(disk.f_bavail * disk.f_frsize, O.GIB)

    def retire(self):
        try:
            for brain, graph in reversed(self.graphs):
                S.close_connected_standard_sensory(brain)
                graph.close()
            for leaf in self.leaves:
                runtime = leaf.decoder._modules.get("standard_regional")
                if runtime is not None:
                    runtime.sensory.retry_sensory_output_custody()
                    runtime.retry_cleanup(); runtime.close()
            self.limits()
        except BaseException:
            self.retain_scratch = True
            raise

    def ram_rows(self):
        with sqlite3.connect(self.ledger.path) as database:
            return {row[0]: {"bytes": row[1], "state": row[2], "pid": row[3], "committed": row[4]}
                for row in database.execute("SELECT token,bytes,state,pid,committed FROM leases WHERE kind='ram'")}

    def assert_exact_ram_fate(self, before, *, admitted=None, status=None):
        after = self.ram_rows()
        if admitted is not None: self.assertNotIn(admitted._lease.token, after)
        self.assertEqual({key: value for key, value in before.items() if value["state"] == "pending"},
            {key: value for key, value in after.items() if value["state"] == "pending"})
        self.assertFalse(set(after) - set(before))
        retired = {key: value for key, value in before.items() if key not in after}
        for row in retired.values():
            # Exact real reserve reconciles allocated escrow ONLY after its
            # verified sample. A pending/new metadata token may never vanish
            # under this exception; this is not a RAM-zero assertion.
            self.assertEqual(row["state"], "allocated")
            self.assertIs(status["ramAdmissionVerified"], True)
            self.assertLessEqual(row["committed"], status["managedMemorySampleStartedNs"])
            self.assertEqual(row["pid"], os.getpid())
        print("STANDARD_EXACT_RAM_FATE " + json.dumps({"before": before, "after": after,
            "retiredAllocatedOnly": retired, "exactReturnedMetadataToken": None if admitted is None else admitted._lease.token,
            "actualVerifiedSample": None if status is None else {"ramAdmissionVerified": status["ramAdmissionVerified"],
                "sampleStartedNs": status["managedMemorySampleStartedNs"], "rootPid": status["managedMemoryRootPid"],
                "scope": status["managedMemoryScope"]}}, sort_keys=True))

    def leaf(self, number, *, standard=True):
        cfg = config(7 + number, standard=standard)
        leaf = object.__new__(R.NativeRegion); torch.nn.Module.__init__(leaf)
        leaf.config = cfg
        leaf.identity = R.RegionIdentity("region" + str(number), "parent" + str(number), sha(str(number).encode()))
        with self.pager.construction(), F.standard_region_initialization(leaf, cfg) as generator:
            if standard: F.require_standard_region_initialization(leaf, cfg, generator)
            decoder = object.__new__(M.OmniDecoder); torch.nn.Module.__init__(decoder)
            # SAME production source body, not a returned mock decoder or
            # envelope replacement. Common configuration validated above.
            if not standard:
                generator = torch.Generator(device="cpu").manual_seed(700 + number)
            with M.native_packed_initialization(generator):
                M.OmniDecoder._initialize_decoder_source(decoder, cfg)
                leaf.decoder, leaf.modalities = decoder, ModalityHub(cfg)
            object.__setattr__(leaf, "_recall", None)
            object.__setattr__(leaf, "_learn_memory", None)
            if standard:
                object.__setattr__(leaf, "_standard_core_pager", self.pager)
                object.__setattr__(leaf, "_standard_resource_policy", self.policy)
                object.__setattr__(leaf, "_standard_construction_device", decoder.embedding._native_compute_device)
                F.construct_standard_region(leaf, generator=generator)
        self.leaves.append(leaf)
        return leaf

    def graph(self, *, standard=True, bound=True):
        number = len(self.leaves)
        leaves = [self.leaf(number + index, standard=standard) for index in range(2)]
        cfg = OmniConfig.micro(max_seq_len=8, d_model=8, idea_dim=8, n_heads=1, n_layers=1,
            d_ff=16, vsa_dim=32, router_neurons=4, working_memory_slots=8, native_architecture=None)
        decoder = object.__new__(R.ConnectedOmniDecoder); torch.nn.Module.__init__(decoder)
        decoder.config, decoder.native_core_pager = cfg, self.pager
        decoder.regions, decoder.widths = torch.nn.ModuleList(leaves), (4, 4)
        generator = torch.Generator(device="cpu").manual_seed(991 + number)
        with self.pager.construction(), M.native_packed_initialization(generator):
            decoder.workspace_exchange = R.RegionExchange(decoder.widths)
            hub = R.ConnectedModalityHub(decoder)
        # Closed DATA-only component inventory. These are actual numeric
        # payload hashes, NOT complete/executable brain-generation claims.
        records, parents = [], []
        for leaf in leaves:
            directory = self.root / "engine" / "components" / leaf.identity.region_id
            directory.mkdir(parents=True)
            metadata = G._canonical({"scope": "numeric-component-not-a-brain-source", "config": leaf.config.to_dict()})
            (directory / "brain.json").write_bytes(metadata)
            state_hash = tensor_checksum(leaf.decoder.state_dict(keep_vars=True).values())
            records.append({"regionId": leaf.identity.region_id, "parentId": leaf.identity.parent_id,
                "generationSha256": leaf.identity.generation_sha256, "neuralSha256": state_hash,
                "config": leaf.config.to_dict(), "coreSha256": state_hash, "plasticitySha256": sha(b"numeric-no-plasticity-source"),
                "metadataSha256": sha(metadata), "enginePath": "engine/components/" + leaf.identity.region_id})
            parents.append({"parentId": leaf.identity.parent_id, "regionId": leaf.identity.region_id,
                "generationSha256": leaf.identity.generation_sha256})
        body = {"format": G.FORMAT, "formatVersion": G.FORMAT_VERSION, "regions": records,
            "parents": parents, "deduplication": "identical-complete-neural-state-only"}
        descriptor = {**body, "sha256": sha(G._canonical(body))}
        graph = G.LoadedConnectedRegions(descriptor, decoder, hub, {}, {}, [], {}, nested={})
        brain = object.__new__(B.AdaptiveBrain)
        brain.config, brain.decoder, brain.modalities = cfg, decoder, hub
        brain.core_pager, brain.resource_policy, brain._connected_regions = self.pager, self.policy, graph
        self.graphs.append((brain, graph))
        self.pager.bind_names((("component" + str(number) + ".decoder.", decoder),
            ("component" + str(number) + ".modalities.", hub)))
        if bound: S.bind_connected_standard_sensory(brain, graph)
        return brain, graph, leaves

    @torch.no_grad()
    def test_actual_private_leaf_owners_attach_original_hubs_and_execute_same_root_sensory_without_global_rng(self):
        before = torch.get_rng_state().clone()
        brain, graph, leaves = self.graph()
        original = [id(leaf.modalities) for leaf in leaves]
        for leaf in leaves:
            runtime = leaf.decoder.standard_regional
            for name in ("vision", "image", "audio", "video"):
                self.assertIs(S.sensory_feedback_for(getattr(leaf.modalities, name)), runtime.sensory)
        value = brain.modalities.perception_embedding("image", torch.zeros(1, 3, 8, 8))
        self.assertEqual(tuple(value.shape), (1, 8)); self.assertTrue(bool(torch.isfinite(value).all()))
        del value; gc.collect()
        for leaf in leaves: leaf.decoder.standard_regional.sensory.retry_sensory_output_custody()
        self.assertEqual(original, [id(leaf.modalities) for leaf in graph.decoder.regions])
        self.assertNotIn("standard_regional", brain.decoder._modules)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.limits()

    def test_actual_native16_decoder_state_strict_io_reconstructs_fresh_owners_then_reissues_binding(self):
        brain, graph, leaves = self.graph()
        source = leaves[0].decoder
        source.standard_regional.sensory.heads[next(iter(source.standard_regional.sensory.heads))].fill_ternary_(1)
        state = source.state_dict(keep_vars=True)
        source_hash = tensor_checksum(state.values())
        path = self.root / "native16-component.safetensors"
        size = sum(value.numel() * value.element_size() for value in state.values()) + O.MIB
        lease = self.policy.reserve_spill(size, "strict numeric native16 component checkpoint")
        try: atomic_save_tensors_bounded(path, {"decoder." + key: value for key, value in state.items()}, spill_lease=lease)
        finally: lease.backing_closed(); lease.release()
        target_brain, target_graph, targets = self.graph(bound=False)
        target = targets[0].decoder
        self.assertIsNot(target, source); self.assertIsNot(target.standard_regional, source.standard_regional)
        self.assertNotEqual(tensor_checksum(target.state_dict(keep_vars=True).values()), source_hash)
        load_module_bounded(target, BoundedTensorFile(path), "decoder.")
        self.assertEqual(tensor_checksum(target.state_dict(keep_vars=True).values()), source_hash)
        hub = targets[0].modalities
        S.bind_connected_standard_sensory(target_brain, target_graph)
        self.assertIs(targets[0].modalities, hub)
        self.assertIs(S.sensory_feedback_for(hub.vision), target.standard_regional.sensory)
        self.limits()

    def test_copied_reference_foreign_root_and_registered_hub_swap_refuse_without_rcc_admission(self):
        brain, graph, leaves = self.graph()
        first, second = leaves
        held = self.ram_rows()
        back = second.modalities.vision.__dict__["_standard_sensory_feedback"]
        second.modalities.vision.__dict__["_standard_sensory_feedback"] = first.modalities.vision.__dict__["_standard_sensory_feedback"]
        try:
            with self.assertRaises(ValueError): S.sensory_feedback_for(second.modalities.vision)
        finally: second.modalities.vision.__dict__["_standard_sensory_feedback"] = back
        hub = first.modalities
        first.modalities = second.modalities
        try:
            with self.assertRaises(ValueError): S.sensory_feedback_for(hub.vision)
        finally: first.modalities = hub
        foreign = object.__new__(B.AdaptiveBrain); foreign.__dict__.update(brain.__dict__)
        with self.assertRaises(ValueError): S.bind_connected_standard_sensory(foreign, graph)
        copied_graph = G.LoadedConnectedRegions(graph.descriptor, graph.decoder, graph.modalities,
            graph.memories, graph.snapshot_metadata, graph.index_owners, graph.graph_sources, nested=graph.nested)
        foreign._connected_regions = copied_graph
        with self.assertRaises(ValueError): S.bind_connected_standard_sensory(foreign, copied_graph)
        self.assertEqual(self.ram_rows(), held)

    def test_binding_callback_swap_and_typed_quota_refusal_keep_exact_retired_slot_and_rcc_fate(self):
        brain, graph, leaves = self.graph(bound=False)
        original = leaves[0].modalities
        held = self.ram_rows()
        code = O.ResourcePolicy.reserve_ram.__code__
        fired = []
        def profile(frame, event, result):
            if (not fired and event == "return" and frame.f_code is code
                    and frame.f_locals["operation"] == "Standard retained connected sensory binding metadata"):
                fired.append(result)
                leaves[0].modalities = leaves[1].modalities  # real registered-object mutation, no forged grant
        previous = sys.getprofile(); sys.setprofile(profile)
        try:
            with self.assertRaises(ValueError): S.bind_connected_standard_sensory(brain, graph)
        finally: sys.setprofile(previous); leaves[0].modalities = original
        self.assertEqual(len(fired), 1)
        self.assert_exact_ram_fate(held, admitted=fired[0], status=fired[0].status)
        retired = brain.__dict__["_standard_connected_sensory_owner"]
        self.assertTrue(retired.closed); self.assertIsNone(retired.lease)
        with self.assertRaises(ValueError): S.bind_connected_standard_sensory(brain, graph)
        # A DIFFERENT disposable actual graph exercises the known pre-admission
        # path; never pretend the retired original slot can issue a new bind.
        other, other_graph, _ = self.graph(bound=False)
        held = self.ram_rows()
        self.ledger.set_ram_ceiling(0)
        try:
            with self.assertRaises(O.NeuralStateResourcePause) as caught: S.bind_connected_standard_sensory(other, other_graph)
            owner = other.__dict__["_standard_connected_sensory_owner"]
            self.assertTrue(owner.closed); self.assertIsNone(owner.lease); self.assertFalse(owner.reservation_pending)
            with self.assertRaises(ValueError): S.bind_connected_standard_sensory(other, other_graph)
            self.assert_exact_ram_fate(held, status=caught.exception.status)
        finally: self.ledger.set_ram_ceiling(None)

    def test_partial_two_leaf_close_deactivates_every_binding_before_later_cleanup_refusal(self):
        brain, graph, leaves = self.graph()
        owner = brain.__dict__["_standard_connected_sensory_owner"]
        bindings = [leaf.decoder.standard_regional.sensory._connected_binding for leaf in leaves]
        metadata = leaves[1].decoder.standard_regional._metadata
        faults = []
        def failed_close():
            faults.append(True)
            for binding in bindings:
                with self.assertRaises(ValueError): binding.require(binding.sensory())
            raise OSError("controlled later leaf metadata cleanup refusal")
        with patch.object(metadata, "close", side_effect=failed_close):
            with self.assertRaisesRegex(OSError, "later leaf") as caught: graph.close()
        self.assertIs(caught.exception.connected_retirement_owner, graph)
        self.assertEqual(faults, [True]); self.assertFalse(owner.active); self.assertTrue(owner.closed)
        self.assertIsNone(owner.lease)
        self.assertIsNone(leaves[0].decoder.standard_regional._metadata)
        self.assertIs(leaves[1].decoder.standard_regional._metadata, metadata)
        for binding in bindings:
            with self.assertRaises(ValueError): binding.require(binding.sensory())
        graph.close()  # exact same owner/metadata, no reload/new bind/knowledge clear
        self.assertIsNone(leaves[1].decoder.standard_regional._metadata)

    def test_fixed_public_stage2_refusal_and_old_native16_attachment_noop(self):
        _, graph, _ = self.graph()
        with self.assertRaisesRegex(RuntimeError, "forward/cache/history/learning"):
            G.require_public_connected_standard_execution(self.root, graph.descriptor)
        brain, legacy, leaves = self.graph(standard=False, bound=False)
        held, before = self.ledger.status()["ramEscrowBytes"], torch.get_rng_state().clone()
        S.bind_connected_standard_sensory(brain, legacy)
        self.assertNotIn("_standard_connected_sensory_owner", brain.__dict__)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], held)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        G.require_public_connected_standard_execution(self.root, legacy.descriptor)
        self.assertTrue(all("standard_regional" not in leaf.decoder._modules for leaf in leaves))
