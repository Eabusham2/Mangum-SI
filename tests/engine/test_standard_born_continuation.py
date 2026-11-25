"""DRAFT: factory-born native16 checkpoint -> fresh owner -> exact cursor.

Only tiny existing operators are assembled on an OmniDecoder.__new__ shell.
AdaptiveBrain/OmniDecoder __init__, public Build, model Load and training are
forbidden. Actual Standard birth, ResourcePolicy/SQLite leases, native and
working pagers, MutableStateStore, bounded tensor loader, source seal, execution
codec and generation methods are used without replacing their validators.

The genuine mutable-state manifest binds the core blob AND the actual encoded
cursor/file inventory in its metadata. There is no invented brain.json,
CompletedTurn, Store receipt, saved-parent selector or source grant. This is a
CPU component-checkpoint/lifecycle join, not full Brain.save/global-CAS or new
Standard availability/quality/device qualification. OS readings are controlled
as in the existing tiny learning-policy fixture. Engine source is untouched.
"""
from contextlib import ExitStack
import gc
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_standard_regional import PACKAGE, N

F = importlib.import_module(PACKAGE + ".standard_native_factory")
A = importlib.import_module(PACKAGE + ".standard_native_architecture")
C = importlib.import_module(PACKAGE + ".config")
P = importlib.import_module(PACKAGE + ".native_core_paging")
W = importlib.import_module(PACKAGE + ".working_attention_paging")
O = importlib.import_module(PACKAGE + ".offload")
D = importlib.import_module(PACKAGE + ".device_resources")
S = importlib.import_module(PACKAGE + ".shared_resource_ledger")
Q = importlib.import_module(PACKAGE + ".modalities")
E = importlib.import_module(PACKAGE + ".standard_regional_eligibility")
K = importlib.import_module(PACKAGE + ".execution_state_codec")
X = importlib.import_module(PACKAGE + ".execution_compatibility")
U = importlib.import_module(PACKAGE + ".generation_cursor")
IO = importlib.import_module(PACKAGE + ".bounded_tensor_io")
J = importlib.import_module(PACKAGE + ".persistence")
B = importlib.import_module(PACKAGE + ".brain")
R = importlib.import_module(PACKAGE + ".standard_readiness")


class BrainShell(SimpleNamespace):
    """Weak-referenceable original host; never constructs a complete brain."""


class StandardBornContinuationCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        self.directory = Path(self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-standard-born-continuation-")))
        self.ledger = S.SharedResourceLedger(self.directory / "quota.sqlite3", process_alive=lambda _pid: True)
        reading = O.ResourceReading(32 * O.GIB, 24 * O.GIB, O.MIB, 128 * O.GIB, 100 * O.GIB)
        self.policy = O.ResourcePolicy(self.directory, disk_reserve_bytes=O.GIB, reading_provider=lambda: reading,
            shared_resource_owner_id="born-standard", shared_storage_pool_bytes=32 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        settings = {"version": 1, "allocations": [], "allowStorageSpill": True,
            "autoIncreaseStorage": False, "storageDirectories": []}
        self.policy.device_resources = D.DeviceResourceManager(settings, policy=self.policy)
        self.roots, self.cursors, self.readers = [], [], []
        self.scope.callback(self.retire)
        self.scope.enter_context(patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder construction forbidden")))
        self.scope.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain construction forbidden")))

    def retire(self):
        for cursor in reversed(self.cursors): cursor.close()
        for reader in reversed(self.readers): reader.close()
        gc.collect()
        for root in reversed(self.roots):
            F.close_standard_regional(root)
            root.working_attention_pager.close()
            root.core_pager.close()
        # Allocated native/activity bytes remain real residency escrow until
        # verified RSS, not pending promises that this test force-removes.
        with self.ledger._transaction() as database:
            self.assertEqual(database.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)

    @staticmethod
    def config():
        shape = {"dModel": 4, "layers": 1, "feedForward": 8, "nHeads": 1,
            "vsaDimensions": 16, "routerNeurons": 2, "modalityChannels": 2,
            "imageSize": 8, "audioSamples": 4, "videoFrames": 2,
            "workingMemoryItems": 8, "workspaceLatents": 8, "vocabSize": 261, "liquidMode": "cfc"}
        descriptor = A.make_standard_native_architecture(shape, "micro", {"routerStorageLayout": "block-sparse-v1"})
        # Actual saved/research configuration parser, not public from_external
        # with its source-owned readiness gate patched or bypassed.
        return C.OmniConfig.from_dict({"native_architecture": descriptor, "hardware_tier": "micro", "seed": 7,
            "d_model": 4, "idea_dim": 4, "n_layers": 1, "d_ff": 8, "n_heads": 1,
            "vsa_dim": 16, "router_neurons": 2, "modality_channels": 2,
            "image_size": 8, "audio_samples": 4, "video_frames": 2,
            "working_memory_slots": 8, "max_seq_len": 8, "vocab_size": 261,
            "liquid_mode": "cfc", "dropout": 0., "gradient_checkpointing": False})

    def born(self, name, *, saved_config=None, loading=False):
        config = self.config() if saved_config is None else C.OmniConfig.from_dict(saved_config)
        pager = P.NativeCorePager(self.directory / name / "native", cpu_hot_bytes=O.MIB,
            resource_policy=self.policy, reserve_disk=self.policy.require_disk)
        working = W.WorkingAttentionPager(self.directory / name / "working", resource_policy=self.policy,
            resident_budget_bytes=65536, scratch_budget_bytes=O.MIB, device_tile_budget_bytes=O.MIB,
            page_tokens=4, compute_device=torch.device("cpu"))
        decoder = object.__new__(N.OmniDecoder)
        torch.nn.Module.__init__(decoder)
        decoder.config, decoder.native_core_pager = config, pager
        root = BrainShell(brain_id="born-standard", config=config, decoder=decoder, core_pager=pager,
            working_attention_pager=working, resource_policy=self.policy, device=torch.device("cpu"), _connected_regions=None)
        self.roots.append(root)  # Own partial construction before callbacks.
        hub = object.__new__(Q.ModalityHub)
        torch.nn.Module.__init__(hub)
        hub.config = config
        for field, kind in (("vision", Q.TinyVisionEncoder), ("image", Q.TinyImageImagination),
                ("audio", Q.TinyAudioCodec), ("video", Q.TinyVideoImagination)):
            component = object.__new__(kind)
            torch.nn.Module.__init__(component)
            setattr(hub, field, component)
        root.modalities = hub
        with pager.construction(from_checkpoint=loading), F.standard_native_initialization(config) as generator:
            # Same tiny actual method/operator recipe as the existing native
            # generation shell; no complete decoder/hub constructor.
            decoder.embedding = N.PackedAdaptiveTernaryEmbedding(config.vocab_size, config.d_model, padding_idx=0)
            decoder.global_workspace = N.GlobalWorkspace(config.d_model, 8, iterations=1)
            decoder.workspace_strength = N.PackedAdaptiveTernaryScalar(.12)
            decoder.memory_projection = N.PackedAdaptiveBitLinear(4, 4)
            decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.15)
            decoder.blocks = torch.nn.ModuleList([N.DecoderBlock(config)])
            decoder.experts = torch.nn.ModuleList([N.TernaryExpert(4, 8)])
            decoder.expert_prototypes = torch.nn.ModuleList([N.PackedAdaptiveBitLinear(4, 1)])
            decoder.final_norm = N.RMSNorm(4)
            decoder.language_head = N.PackedAdaptiveBitLinear(4, config.vocab_size)
            decoder.action_policy = N.ActionPolicyHead(4)
            owner = F.construct_standard_regional(root, generator=generator)
        pager.bind_names((("decoder.", decoder),))
        decoder.configure_working_attention(working)
        decoder.eval()
        self.assertIs(owner.working_pager, working)
        self.assertIs(owner.sensory._brain(), root)
        self.assertIs(owner.sensory._hub(), hub)
        self.assertEqual(len([node for node in owner.modules() if type(node) is N.PackedAdaptiveBitLinear]), 21)
        return root

    @staticmethod
    def checksum(core):
        return J.tensor_checksum((core[name] for name in sorted(core)), chunk_bytes=65536)

    @torch.no_grad()
    def fixture_neural_sentinels(self, root):
        # Deterministic native bias makes an explicit caller-length test reach
        # eviction/suspension, not a scripted logits/sampler/EOS replacement.
        head = root.decoder.language_head
        head.fill_ternary_(0)
        with head._packed_residency_scope(torch.device("cpu")):
            levels = torch.zeros((1, root.config.vocab_size), dtype=torch.int8)
            levels[0, 68] = 1  # Native UTF-8 byte token A; not EOS/PAD/BOS.
            replacement = N.pack_ternary_weight(levels)
            with N.packed_diagnostic_write(head, head._packed_forward_bias, replacement):
                head._packed_forward_bias.copy_(replacement)
        node = root.decoder.standard_regional.input["r0"]
        replacement = torch.full_like(node._connection_state, 0xb4)  # strength5/resistance11.
        with N.packed_diagnostic_write(node, node._connection_state, replacement):
            node._connection_state.copy_(replacement)
        node.add_parallel_connection_(0, 0, sign=1, strength=3)

    @torch.no_grad()
    def test_actual_born_owner_checkpoint_fresh_deferred_restore_then_same_cursor_resume_and_retirement(self):
        readiness = R.standard_architecture_readiness()
        self.assertEqual(readiness["publicAvailability"], "blocked")
        global_rng = torch.random.get_rng_state().clone()
        source = self.born("source")
        self.fixture_neural_sentinels(source)
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        prompt = torch.tensor([[1]], dtype=torch.long)
        options = dict(max_new_tokens=12, top_k=1, printable_only=False, seed=13)
        expected, expected_entropy = source.decoder.generate(prompt, **options)
        self.assertEqual(expected.shape[1], 13)
        expected_tokens = expected.detach().clone()
        E.take_standard_contribution(expected)
        del expected
        gc.collect()

        calls = []
        def suspend():
            calls.append(True)
            return len(calls) == 10
        with self.assertRaises(U.NativeGenerationSuspended) as raised:
            source.decoder.generate(prompt, suspension_check=suspend, **options)
        original = raised.exception.cursor
        self.cursors.append(original)
        self.assertGreater(original.window_start, 0)
        history = original.standard_activity.history
        prefix_frontier, prefix_position = history.source_frontier, history.transition_frontier
        prefix_values = history._root.state.activity.clone()
        prefix_records = tuple(history._root.records)
        sampled = original.generated.shape[1] - original.input_length
        source_rng = original.rng_state.clone()
        parallel = source.decoder.standard_regional.input["r0"].parallel_connection_records()
        with self.assertRaisesRegex(RuntimeError, "live private frontiers"):
            F.close_standard_regional(source)

        execution = self.directory / "activity"
        execution.mkdir()
        writer = K.ExecutionStateWriter(execution, policy=self.policy)
        tree = writer.encode(original)
        self.assertEqual(tree["kind"], "standard-regional-generation-v3")
        compatibility = X.capture_execution_compatibility("cpu")
        source.core_pager.flush()
        core = B._prefixed_state(source.decoder, "decoder.")
        core_checksum = self.checksum(core)
        replay = O.DurableReplayBuffer(self.directory / "checkpoint" / "replay.sqlite3", self.policy)
        store = O.MutableStateStore(self.directory / "checkpoint" / "state", source.brain_id, self.policy)
        pointer = store.stage_generation(core=core, plasticity={}, optimizer_state={}, replay=replay,
            metadata={"fixture": "born-standard-component-continuation-not-complete-brain",
                "config": source.config.to_dict(), "nativeArchitectureSha256": source.config.native_architecture["sha256"],
                "coreNames": sorted(core), "neuralStateChecksum": core_checksum,
                "cursor": tree, "cursorFiles": writer.files, "runtimeCompatibility": compatibility})
        store.publish(pointer)  # Real content-addressed selector, not a fixture save stub.
        selected = J.read_json(store.path / "manifest.json")
        self.assertEqual(selected, pointer)
        del core, tree
        original.close()
        source.core_pager.flush()
        gc.collect()
        F.close_standard_regional(source)
        source.working_attention_pager.close()
        source.core_pager.close()

        restored_engine = self.directory / "restored-engine"
        restored_engine.mkdir()
        verified = store.recover(selected, restored_engine, replay)
        metadata = verified["generation"]["metadata"]
        target = self.born("target", saved_config=metadata["config"], loading=True)
        target_owner = target.decoder.standard_regional
        self.assertIsNot(target_owner, source.decoder.standard_regional)
        self.assertIsNot(target.modalities, source.modalities)
        self.assertTrue(all(node._native_loading_checkpoint for node in target.decoder.modules()
            if isinstance(node, (N.PackedAdaptiveBitLinear, N.PackedAdaptiveTernaryEmbedding))))
        core_reader = IO.BoundedTensorFile(restored_engine / "core.safetensors", chunk_bytes=65536)
        IO.load_module_bounded(target.decoder, core_reader, "decoder.")
        target.core_pager.finish_load()
        target.core_pager.bind_names((("decoder.", target.decoder),))
        target_core = B._prefixed_state(target.decoder, "decoder.")
        self.assertEqual(sorted(target_core), metadata["coreNames"])
        self.assertEqual(self.checksum(target_core), metadata["neuralStateChecksum"])
        self.assertLessEqual(core_reader.peak_transfer_bytes, 65536)
        self.assertEqual(target_owner.input["r0"].parallel_connection_records(), parallel)
        del target_core
        # This is the real caller precondition for bind_verified_cache: actual
        # selected generation verified/recovered, every destination loaded and
        # exact registered learned-byte checksum matched. No JSON verified flag.
        X.require_execution_compatibility(metadata["runtimeCompatibility"], "cpu")
        reader = K.ExecutionStateReader(execution, metadata["cursorFiles"], pager=target.working_attention_pager,
            device="cpu", policy=self.policy)
        self.readers.append(reader)
        restored = reader.decode(metadata["cursor"])
        self.cursors.append(restored)
        restored.bind_verified_cache(target.decoder)
        activity = restored.standard_activity
        self.assertIs(activity.root(), target.decoder)
        self.assertIs(activity.runtime, target_owner)
        self.assertEqual(activity.history.source_frontier, prefix_frontier)
        self.assertEqual(activity.history.transition_frontier, prefix_position)
        self.assertEqual(tuple(activity.history._root.records), prefix_records)
        self.assertTrue(torch.equal(activity.history._root.state.activity, prefix_values))
        self.assertTrue(torch.equal(restored.rng_state, source_rng))
        with self.assertRaisesRegex(RuntimeError, "live private frontiers"):
            F.close_standard_regional(target)
        events = []
        actual, entropy = target.decoder.generate(prompt, resume_cursor=restored,
            token_callback=lambda *_args, **_kwargs: events.append(True), **options)
        self.assertTrue(torch.equal(actual, expected_tokens))
        self.assertEqual(entropy, expected_entropy)
        self.assertEqual(len(events), 12 - sampled)
        contribution = E.take_standard_contribution(actual)
        self.assertIsNotNone(contribution)
        self.assertEqual(contribution["source"]["sourceFrontier"], 12)
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        del contribution, actual, activity, history
        restored.close()
        reader.close()
        gc.collect()
        F.close_standard_regional(target)
        target.working_attention_pager.close()
        target.core_pager.close()
        self.assertEqual(R.standard_architecture_readiness(), readiness)


if __name__ == "__main__":
    unittest.main()
