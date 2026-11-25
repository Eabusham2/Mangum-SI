"""Actual tiny recursive checkpoint composition, not app creation/load/train.

Only native component factories and unbound private restore methods execute.
The test loader deliberately refuses complete brain and decoder constructors.
"""
from __future__ import annotations
import importlib
import faulthandler
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import test_ultra_complete_state as single

P = single.PACKAGE
RETAINED_FIXTURE_ENGINE = os.environ.get("OMNI_ULTRA_COMPLETE2_FIXTURE_ENGINE")
X = importlib.import_module(P + ".ultra_connected_complete")
B = importlib.import_module(P + ".ultra_connected_birth")
PP = importlib.import_module(P + ".ultra_private_parent")
PR = importlib.import_module(P + ".ultra_private_restore")
L = importlib.import_module(P + ".liquid")
O = importlib.import_module(P + ".offload")
OmniConfig = importlib.import_module(P + ".config").OmniConfig


def config(width=1):
    return OmniConfig(name="Tiny component fixture", seed=17, hardware_tier="ultra-workstation", d_model=width, idea_dim=width,
        d_ff=width * 2, n_layers=0, n_heads=1, dropout=0., vocab_size=261, max_seq_len=16, gradient_checkpointing=False,
        vsa_dim=16 * width, router_neurons=2 * width, working_memory_slots=8, modality_channels=1, image_size=8, audio_samples=16,
        video_frames=2, membrane_leak=.9, firing_threshold=1., stdp_learning_rate=.01,
        stdp_tau_pre=20., stdp_tau_post=20., stdp_a_plus=.01, stdp_a_minus=.012,
        metaplasticity=False, metaplasticity_rate=0., slow_stability_strength=0., liquid_mode="cfc", liquid_steps=1)


def native_source(host, cfg):
    N, S, NC, V = single.N, single.S, single.NC, single.V
    root, width = torch.nn.Module(), cfg.d_model
    decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
    decoder.config, decoder.native_core_pager = cfg, None
    decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, width)
    decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
    decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12), N.PackedAdaptiveTernaryScalar(.15)
    decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
    decoder.final_norm, decoder.language_head = N.RMSNorm(width), N.PackedAdaptiveBitLinear(width, 261)
    decoder.action_policy, decoder.internal_action_policy = N.PackedAdaptiveBitLinear(width, len(N.ACTION_KINDS)), N.PackedAdaptiveBitLinear(width, len(N.ACTION_KINDS))
    decoder.tool_route_head, decoder.action_argument_head = N.ToolRouteHead(width), N.ActionArgumentHead(width)
    decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
    decoder._ultra_cortical_region = host.backend.construct_cortical_region(width)
    root.decoder, root.memory_bridge = decoder, N.PackedAdaptiveBitLinear(cfg.vsa_dim, width)
    root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(width, 2 * width), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(2 * width, width))
    root.router, root.liquid = S.AssociativeSpikingRouter(width, cfg.router_neurons), L.LiquidController(width)
    root.modalities = torch.nn.Module(); root.modalities.projection = N.PackedAdaptiveBitLinear(width, width)
    root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (cfg.vsa_dim,), {"seed": cfg.seed})
    return root


class ConnectedCompleteCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        faulthandler.dump_traceback_later(90, repeat=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        self.fixture = single.sql_fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.root, self.policy = self.fixture.root, self.fixture.policy
        self.policy.execution_device = "cpu"
        # This is the Ultra-workstation fixture, not the SQL-only 2GiB
        # fixture. The composed reader correctly pre-admits its simultaneous
        # source-manifest envelopes under this ONE shared policy.
        self.policy.reading_provider = lambda: O.ResourceReading(16 * O.GIB, 8 * O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB)
        self.shells, self.sources = [], []
        self.addCleanup(self.close_shells)
        Brain = importlib.import_module(P + ".brain").AdaptiveBrain
        self.Shell = type("TinyConstructorFreeConnectedShell", (SimpleNamespace,),
            {"__eq__": object.__eq__, "__hash__": object.__hash__,
             **{name: value for name, value in vars(Brain).items() if isinstance(value, (staticmethod, classmethod))}})
        self.forbidden = patch.object(Brain, "__init__", side_effect=AssertionError("complete brain constructor forbidden"))
        self.forbidden.start(); self.addCleanup(self.forbidden.stop)
        self.decoder_forbidden = patch.object(single.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden"))
        self.decoder_forbidden.start(); self.addCleanup(self.decoder_forbidden.stop)

    def close_shells(self):
        # Composite lifetime must withdraw its views/domains before retiring
        # any private children that it actually adopted.
        shells = sorted(reversed(self.shells), key=lambda brain: int(type(brain.__dict__.get("_ultra_native_host")).__name__ != "UltraConnectedBrainHost"))
        for brain in shells:
            if callable(getattr(brain, "close", None)): brain.close()
        for source in reversed(self.sources): source.close()

    def shell(self, storage, brain_id, cfg):
        storage, engine = Path(storage), Path(storage) / "engine"
        engine.mkdir(parents=True, exist_ok=True)
        values, _host = single.sql_fixture.activity.ActivityCases.fixture(self)
        brain = self.Shell(**vars(values)); self.shells.append(brain)
        brain.brain_id, brain.storage_path, brain.engine_path = brain_id, storage, engine
        brain.config, brain.resource_policy, brain._connected_regions, brain._connected_graph_states = cfg, self.policy, None, None
        brain.liquid_state = torch.zeros(1, cfg.d_model)
        Brain = importlib.import_module(P + ".brain").AdaptiveBrain
        brain._reserve_core_diagnostic_state = lambda count: Brain._reserve_core_diagnostic_state(brain, count)
        brain._live_paging_cache_directory = engine / ".native-cache"; brain._live_paging_cache_directory.mkdir()
        brain._allow_substrate_growth = lambda _size: True
        brain._native_core_budget_for_device = lambda _reading: {"liveCoreHotBytes": O.MIB}
        brain._owned_activity_clock = lambda: brain.activity_clock
        brain.activity_clock = single.CLOCK.ActivityClock(12.5, paused=True)
        brain._drain_packed_stability_events, brain._attention_epoch = lambda: 0, lambda: 0
        brain.replay, brain.paged_working_memory = O.DurableReplayBuffer(engine / "replay.sqlite3", self.policy), O.PagedWorkingMemory(engine / "working.sqlite3", self.policy)
        brain.replay.append(torch.tensor([.5, -0., 2.]))
        brain.paged_working_memory.bind_activity_clock(lambda: 12.5, checkpoint_wall_at=12345.)
        brain.paged_working_memory.append(torch.tensor([.25]), {"id": "actual-child-row", "original": brain_id})
        brain.conversation = single.CONVERSATION.NeuralConversationLedger(engine / "conversation.sqlite3", brain_id)
        brain.messages, brain.traces, brain.completed_chat_turns = [], [], []
        brain.current_context, brain.recent_token_context = {"tokenCount": 2, "tokenHash": "original-context"}, [1, 2]
        brain.recent_token_activity = single.RECENT.RecentTokenActivity([{"tokenCount": 2, "afterimageId": "original-episode"}])
        brain.tokenizer = SimpleNamespace(human_id=3)
        brain.ingestion_checkpoints, brain.ingestion_joint_generation, brain.mutable_state_manifest = {}, None, None
        brain._fresh_attention_paged_clear_pending, brain.resource_pause = False, None
        brain.counters, brain.connected_runtime_adoption, brain.connected_pending_ingestions, brain.connected_executions = {"training_steps": 0}, None, [], None
        brain._metadata = lambda: self.metadata(brain)
        brain.parameter_checksum = lambda: single.F.ultra_native_checksum((*[getattr(brain, name) for name in single.H.MODULE_NAMES],
            *brain._ultra_native_host.result.substrate_owners), reserve=brain._reserve_core_diagnostic_state)
        def close():
            owner = brain.__dict__.get("_ultra_complete_state_owner")
            if owner is not None: owner.close()
            brain.conversation.close()
            host = brain.__dict__.get("_ultra_native_host")
            if host is not None: host.close()
        brain.close = close
        return brain

    def fresh(self, storage, brain_id="parent-original", cfg=None):
        cfg = config() if cfg is None else cfg
        brain = self.shell(storage, brain_id, cfg)
        host = single.H.UltraNativeBrainHost(self.policy, brain._live_paging_cache_directory / "pages", brain_id,
            seed=cfg.seed, cpu_hot_bytes=O.MIB, envelopes={"metadata_budget_bytes": 2 * O.MIB, "auxiliary_budget_bytes": O.MIB})
        root = host.build(lambda: native_source(host, cfg))
        self.attach(brain, host, root)
        return brain

    @staticmethod
    def attach(brain, host, root):
        brain._ultra_native_host, brain.memory = host, root.memory
        for name in single.H.MODULE_NAMES: setattr(brain, name, getattr(root, name))

    @staticmethod
    def metadata(brain):
        value = {"schema_version": 1, "release_format": "stable-1.0", "format": "omni-cortex-engine", "brain_id": brain.brain_id,
            "name": brain.config.name, "config": brain.config.to_dict(), "updated_at": brain.updated_at,
            "mutable_state": brain.mutable_state_manifest, "substrate": {"persistence": brain.memory.persistence_manifest},
            "conversation": brain.conversation.summary(), "current_context": brain.current_context,
            "recent_token_context": brain.recent_token_context, "recent_token_activity": brain.recent_token_activity.metadata(brain.recent_token_context),
            "activity_clock": brain.activity_clock.snapshot(), "ingestion_checkpoints": brain.ingestion_checkpoints,
            "ingestion_joint_generation": brain.ingestion_joint_generation, "attention_overlay": brain.memory.attention_overlay_metadata(),
            "counters": brain.counters, "files": {}}
        if brain._connected_regions is not None:
            value.update(connected_regions=brain._connected_regions.descriptor, connected_graph_states=None,
                connected_layout=brain.decoder.layout(), connected_runtime_adoption=brain.connected_runtime_adoption,
                connected_pending_ingestions=brain.connected_pending_ingestions, connected_executions=brain.connected_executions)
        return value

    def private_component_loader(self, _cls, storage, metadata, **kwargs):
        pointer, body = single.C.validate_parent(metadata)
        cfg = OmniConfig(**body["config"])
        source = kwargs["_private_parent_source"]
        source.require_loader(storage, metadata)
        if body.get("ultra_connected") is not None:
            saved = importlib.import_module(P + ".ultra_connected_restore")
            brain = self.shell(storage, body["brain_id"], cfg)
            plan = saved.verified_connected_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path,
                config=cfg, pointer=pointer, metadata=body, parent_source=source)
            with patch.object(single.C, "load_complete_brain", self.private_component_loader):
                host, root = plan.construct_for(brain)
            self.attach(brain, host, root)
        else:
            brain = self.fresh(storage, body["brain_id"], cfg)
            plan = PR.verified_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path, config=cfg, pointer=pointer,
                native_identity=body["nativeIdentity"], parent_source=source)
            private, root = brain._ultra_native_host, brain._ultra_native_host.result.module
            with patch.object(PR, "construct_unpublished_brain_host", return_value=(private, root)):
                plan.construct_for(brain)
        owner = single.C.owned_complete_state(brain)
        state = owner.host_store.load(pointer, lazy=True)
        single.C.restore_complete_components(brain, state, plan=plan, owner=owner)
        owner.neural_store.recover_current(state["neural"])
        owner.memory_store.recover_current(state["memory"])
        owner.host_store.recover_current(pointer)
        brain.ultra_state_manifest = metadata["ultra_state"]
        brain.__dict__["_ultra_private_parent_source"] = source
        plan.finish()
        return brain

    def joined(self):
        original = self.fresh(self.root / "original")
        single.C.owned_complete_state(original).save_checkpoint()
        brain = self.shell(self.root / "joined", "joined-runtime", config(2))
        sources = []
        with patch.object(single.C, "load_complete_brain", self.private_component_loader):
            for region in ("left", "right"):
                source = PP.stage_connected_parent_source(original.engine_path, brain.engine_path, region, policy=self.policy)
                self.sources.append(source)
                source.restore(); sources.append(source)
        host, root, wrapper = B.construct_connected_source_forest(brain, tuple(sources), bridge_owner_id=brain.brain_id)
        self.attach(brain, host, root); brain._connected_regions = wrapper
        PP.adopt_private_parent_shells(host, tuple(sources))
        return brain, single.C.owned_complete_state(brain), original

    def test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas(self):
        brain, owner, original = self.joined()
        original_bytes = (original.engine_path / "brain.json").read_bytes()
        before = brain.parameter_checksum()
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG mutation")):
            receipt = owner.save_checkpoint()
        self.assertTrue(receipt["committed"])
        self.assertEqual(receipt["parameterChecksum"], before)
        metadata = json.loads((brain.engine_path / "brain.json").read_text())
        pointer, body = single.C.validate_parent(metadata)
        state = owner.host_store.load(pointer, lazy=True)
        self.assertEqual(state["version"], 2)
        self.assertEqual(state["metadata"], body)
        self.assertEqual(len(metadata["ultra_connected"]["parents"]), 2)
        self.assertEqual(len(owner.host.pools), 3)
        self.assertTrue(all(child.resources.policy is self.policy for child in owner.children))
        for parent in metadata["ultra_connected"]["parents"]:
            for role in ("source", "current"):
                child = json.loads((brain.engine_path / parent[role + "EnginePath"] / "brain.json").read_text())
                self.assertEqual(child["ultra_state"], parent["sourceOriginalParent" if role == "source" else "currentParent"])
        self.assertEqual((original.engine_path / "brain.json").read_bytes(), original_bytes)
        self.assertFalse((brain.engine_path / "core.safetensors").exists())

    def test_actual_complete2_restore_keeps_original_current_and_global_native_owners_distinct(self):
        brain, owner, original = self.joined()
        owner.save_checkpoint()
        before = (brain.engine_path / "brain.json").read_bytes()
        selected = json.loads(before)
        expected = brain.parameter_checksum()
        target = PP.stage_private_parent_source(brain.engine_path, self.root / "restored-complete2", "outer", policy=self.policy)
        self.sources.append(target)
        # close_shells retires the restored composite before its real source
        # wrappers; a standalone child cleanup cannot precede that lifetime.
        with patch.object(single.C, "load_complete_brain", self.private_component_loader):
            target.restore()
        restored = target.brain
        self.assertEqual(restored.parameter_checksum(), expected)
        self.assertIsNot(restored._ultra_native_host, brain._ultra_native_host)
        self.assertEqual(len(restored._ultra_native_host.pools), 3)
        self.assertTrue(all(source.policy is self.policy for source in restored._ultra_native_host._parent_shells))
        self.assertEqual(single.C.canonical(restored._ultra_native_host.result.domain.descriptor()), single.C.canonical(brain._ultra_native_host.result.domain.descriptor()))
        self.assertEqual(restored.current_context, brain.current_context)
        self.assertEqual(restored.replay.checkpoint(), brain.replay.checkpoint())
        self.assertEqual((brain.engine_path / "brain.json").read_bytes(), before)
        for component, source in zip(selected["ultra_connected"]["parents"], restored._ultra_native_host._parent_shells):
            self.assertEqual(source.original_metadata["ultra_state"], component["sourceOriginalParent"])
            self.assertEqual(source.metadata["ultra_state"], component["currentParent"])
            self.assertNotEqual(source.engine, source.original_engine)
            self.assertEqual(source.host.result.owners[0].owner_id, brain._ultra_native_host.parent_hosts[0].result.owners[0].owner_id)

    @unittest.skipUnless(RETAINED_FIXTURE_ENGINE, "opt-in retained synthetic component fixture only")
    def test_retained_descriptor4_complete2_restores_actual_current_owners_without_rerunning_source_generation(self):
        source_engine = Path(RETAINED_FIXTURE_ENGINE).resolve()
        if not any(part.startswith("omni-ultra-connected-evidence.") for part in source_engine.parts):
            self.fail("only the retained constructor-free component producer is allowed, never an app brain")
        before = (source_engine / "brain.json").read_bytes()
        metadata = json.loads(before)
        self.assertEqual(metadata["config"]["native_architecture"]["formatVersion"], 4)
        target = PP.stage_private_parent_source(source_engine, self.root / "retained-restored", "outer", policy=self.policy)
        self.sources.append(target)
        prototype = native_source
        def source_with_blocks(host, cfg):
            root = prototype(host, cfg)
            root.decoder.blocks.extend(single.N.DecoderBlock(cfg) for _ in range(cfg.n_layers))
            return root
        with patch(__name__ + ".native_source", source_with_blocks), patch.object(single.C, "load_complete_brain", self.private_component_loader):
            target.restore()
        restored = target.brain
        owner = single.C.owned_complete_state(restored)
        state = owner.host_store.load(single.C.validate_parent(metadata)[0], lazy=True)
        self.assertEqual(restored.parameter_checksum(), state["binding"]["parameterChecksum"])
        self.assertEqual(single.C.canonical(restored._ultra_native_host.result.domain.descriptor()), single.C.canonical(metadata["ultra_connected"]["ownership"]))
        self.assertEqual(len(restored._ultra_native_host.pools), 3)
        self.assertEqual([source.parent_id for source in restored._ultra_native_host._parent_shells], ["parent-a", "parent-b"])
        self.assertEqual([len(source.brain.memory.neurons) for source in restored._ultra_native_host._parent_shells], [3, 3])
        self.assertTrue(all(source.policy is self.policy for source in restored._ultra_native_host._parent_shells))
        self.assertEqual((source_engine / "brain.json").read_bytes(), before)


if __name__ == "__main__": unittest.main()
