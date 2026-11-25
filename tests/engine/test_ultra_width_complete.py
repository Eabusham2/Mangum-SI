"""Constructor-free Complete component restore after actual native width growth.

This is not application creation/loading or a portable-copy qualification.
The tiny original six-module source and the typed private restore body are
real; the already built private component is injected only at the constructor
selection seam, with full Brain/OmniDecoder initializers forbidden.
"""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from . import test_ultra_connected_complete as fixture

torch, S, P = fixture.torch, fixture.single, fixture.P
N, NC = S.N, S.NC
M = importlib.import_module(P + ".modalities")
L = importlib.import_module(P + ".liquid")
W = importlib.import_module(P + ".ultra_native_width_layout")
G = importlib.import_module(P + ".ultra_native_width")
T = importlib.import_module(P + ".ultra_native_geometry")
A = importlib.import_module(P + ".ultra_native_architecture")
J = importlib.import_module(P + ".ultra_geometry_journal")
RESTORE_ENGINE = os.environ.get("OMNI_ULTRA_WIDTH_RESTORE_ENGINE")


class BirthConfigCases(unittest.TestCase):
    def body(self):
        cfg = fixture.config(2); cfg.n_layers = 1
        cfg.native_architecture = A.make_ultra_native_architecture(S.H._shape(cfg), {})
        current = cfg.to_dict(); current.update(d_model=4, d_ff=8, n_heads=2, idea_dim=4)
        before, after = (2, 4, 1, 2), (4, 8, 2, 4)
        rng = bytes(torch.Generator(device="cpu").manual_seed(17).get_state().tolist())
        record = J.WidthRecord(0, "single", "decoder", before, after, (), (), ((0, 0, 2),), "0" * 64, rng, rng)
        timeline = dict(format=J.FORMAT, version=J.VERSION, domainOwner="original-owner", scope="single", targetPath="decoder",
            birthGeometry=J.geometry_dict(before), currentGeometry=J.geometry_dict(after), baseExperts=0, baseDepth=1,
            baseRouterNeurons=4, baseRegionEnds=[4], birthParentWidths=[], currentParentWidths=[],
            events=[J.encode_event(J.GeometryEvent("width", 2, record), 0)])
        timeline["sha256"] = J.digest(timeline)
        return {"config": current, "ultra_geometry_timeline": timeline}

    def test_authentic_descriptor_binds_shared_model_and_idea_birth_width(self):
        body = self.body(); original = copy.deepcopy(body)
        result = T.width_constructor_config(body)
        self.assertEqual(tuple(result[key] for key in J.GEOMETRY_FIELDS), (2, 4, 1, 2))
        self.assertEqual(result["native_architecture"], body["config"]["native_architecture"])
        self.assertEqual(body, original)

    def test_birth_binding_does_not_accept_unvalidated_descriptor(self):
        body = self.body(); body["config"]["native_architecture"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(T.UltraNativeGeometryError, "validated construction descriptor"):
            T.width_constructor_config(body)

    def test_other_valid_birth_geometry_cannot_reinterpret_original_descriptor(self):
        body = self.body(); cfg = fixture.config(6); cfg.n_layers = 1
        body["config"]["native_architecture"] = A.make_ultra_native_architecture(S.H._shape(cfg), {})
        with self.assertRaisesRegex(T.UltraNativeGeometryError, "immutable construction provenance"):
            T.width_constructor_config(body)


class WidthCompleteCases(unittest.TestCase):
    def setUp(self):
        retained = os.environ.get("OMNI_ULTRA_WIDTH_EVIDENCE_DIR")
        if retained is None:
            fixture.ConnectedCompleteCases.setUp(self)
        else:
            path = Path(retained).resolve(strict=True)
            if path.is_symlink() or not path.is_dir() or tuple(path.iterdir()):
                raise ValueError("width qualifier requires its explicitly owned empty retained evidence folder")
            class Directory:
                name = str(path)
                def cleanup(self): pass  # Deliberately retain failed/successful producer evidence.
            with patch.object(S.sql_fixture.tempfile, "TemporaryDirectory", return_value=Directory()):
                fixture.ConnectedCompleteCases.setUp(self)
    close_shells = fixture.ConnectedCompleteCases.close_shells
    shell = fixture.ConnectedCompleteCases.shell
    attach = staticmethod(fixture.ConnectedCompleteCases.attach)
    metadata = staticmethod(fixture.ConnectedCompleteCases.metadata)
    def source(self, host, cfg):
        width, root = cfg.d_model, torch.nn.Module()
        decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
        decoder.config, decoder.native_core_pager = cfg, None
        decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, width, padding_idx=0)
        decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
        decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12), N.PackedAdaptiveTernaryScalar(.15)
        decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
        decoder.blocks = torch.nn.ModuleList((N.DecoderBlock(cfg),))
        decoder.final_norm, decoder.language_head = N.RMSNorm(width), N.PackedAdaptiveBitLinear(width, 261)
        decoder.action_policy, decoder.internal_action_policy = N.ActionPolicyHead(width), N.ActionPolicyHead(width)
        decoder.tool_route_head, decoder.action_argument_head = N.ToolRouteHead(width), N.ActionArgumentHead(width)
        decoder.experts, decoder.expert_prototypes = torch.nn.ModuleList(), torch.nn.ModuleList()
        decoder._ultra_cortical_region = host.backend.construct_cortical_region(width)
        root.decoder, root.memory_bridge = decoder, N.PackedAdaptiveBitLinear(cfg.vsa_dim, width, bias=True)
        root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(width, width * 2, bias=True), torch.nn.SiLU(),
            N.PackedAdaptiveBitLinear(width * 2, width, bias=True))
        root.router, root.liquid = S.S.AssociativeSpikingRouter(width, cfg.router_neurons), L.LiquidController(width)
        root.modalities = M.ModalityHub(cfg)
        root.memory = NC.construct_native_substrate(S.V.NeuralSubstrate, (cfg.vsa_dim,), {"seed": cfg.seed})
        return root

    def complete_source(self, cfg, cache_name):
        host = S.H.UltraNativeBrainHost(self.policy, self.root / cache_name, "width-complete", seed=cfg.seed,
            cpu_hot_bytes=S.sql_fixture.O.MIB, envelopes={"metadata_budget_bytes": 8 * S.sql_fixture.O.MIB,
                "auxiliary_budget_bytes": 2 * S.sql_fixture.O.MIB})
        return host, host.build(lambda: self.source(host, cfg))

    def test_actual_width_complete_save_birth_replay_raw_sql_restore_and_current_mapping(self):
        self.policy.disk_reserve_bytes = fixture.O.GIB
        cfg = fixture.config(2); cfg.n_layers = 1
        cfg.native_architecture = A.make_ultra_native_architecture(S.H._shape(cfg), {})
        birth = copy.deepcopy(cfg.native_architecture)
        brain = self.shell(self.root / "width-source", "width-complete", cfg)
        host, root = self.complete_source(cfg, "source-native-cache")
        self.attach(brain, host, root)
        brain._trainable_modules = lambda: tuple(getattr(brain, name) for name in S.H.MODULE_NAMES)
        # These are the new fixture's original accepted source rows, prepared
        # before its first checkpoint, not deletion of failed/user evidence.
        brain.replay.truncate(0); brain.replay.append(torch.tensor([1., -0.]))
        brain.paged_working_memory.clear()
        page = brain.paged_working_memory.append(torch.tensor([.25, .75]), {"assemblyId": "original-width-episode"})
        brain.working_memory, brain.workspace_items = [torch.tensor([.2, .8])], [{"id": "original-hot-source"}]
        brain.memory_lifecycle.afterimage_vectors = [torch.tensor([.3, .9])]
        raw_replay, raw_working = brain.replay.checkpoint(), brain.paged_working_memory.checkpoint()
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        with root.decoder._ultra_native_registry_domain.quiescent_growth():
            G._apply_owned_width(brain, ((host.result.registry_domain, plan),), roots=brain._trainable_modules())
        owner = S.C.owned_complete_state(brain)
        owner.save_checkpoint()
        metadata = json.loads((brain.engine_path / "brain.json").read_text())
        pointer, body = S.C.validate_parent(metadata)
        self.assertEqual(body["config"]["native_architecture"], birth)
        self.assertEqual(body["config"]["d_model"], 4)
        self.restore_saved_parent(metadata, brain.engine_path, raw_replay, raw_working, page, birth)

    @unittest.skipUnless(RESTORE_ENGINE, "explicit retained parent recovery only")
    def test_retained_width_parent_target_only_replay_raw_sql_restore_and_current_mapping(self):
        """Continue a terminal saved-parent failure without producing it again."""
        self.policy.disk_reserve_bytes = fixture.O.GIB
        source = Path(RESTORE_ENGINE).resolve(strict=True)
        if not source.is_dir() or not (source / "brain.json").is_file():
            raise ValueError("retained width recovery needs its explicit actual saved engine")
        def fingerprint():
            return {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(source.rglob("*")) if path.is_file()}
        before = fingerprint()
        engine = self.root / "retained-width-source" / "engine"
        shutil.copytree(source, engine)
        metadata = json.loads((engine / "brain.json").read_text())
        _pointer, body = S.C.validate_parent(metadata)
        replay = fixture.O.DurableReplayBuffer(engine / "replay.sqlite3", self.policy)
        working = fixture.O.PagedWorkingMemory(engine / "working.sqlite3", self.policy)
        pages = working.page_ids(); self.assertEqual(len(pages), 1)
        self.restore_saved_parent(metadata, engine, replay.checkpoint(), working.checkpoint(), pages[0],
            body["config"]["native_architecture"])
        self.assertEqual(fingerprint(), before)

    def restore_saved_parent(self, metadata, engine, raw_replay, raw_working, page, birth):
        pointer, body = S.C.validate_parent(metadata)
        birth_config = T.width_constructor_config(body)
        self.assertEqual(birth_config["d_model"], 2)
        target_cfg = fixture.config(2); target_cfg.__dict__.update(birth_config)
        target_cfg.to_dict = lambda: {key: value for key, value in vars(target_cfg).items() if key != "to_dict"}
        target = self.shell(self.root / "width-target-shell", body["brain_id"], target_cfg)
        target.storage_path, target.engine_path = Path(engine).parent, Path(engine)
        target._live_paging_cache_directory = self.root / "private-width-cache"; target._live_paging_cache_directory.mkdir()
        private, private_root = self.complete_source(target_cfg, "target-native-cache")
        target.replay = fixture.O.DurableReplayBuffer(self.root / "target-replay.sqlite3", self.policy)
        target.paged_working_memory = fixture.O.PagedWorkingMemory(self.root / "target-working.sqlite3", self.policy)
        target.conversation.close()
        target.conversation = S.CONVERSATION.NeuralConversationLedger(target.engine_path / "conversation.sqlite3", target.brain_id)
        restore = fixture.PR.verified_restore_plan(brain_id=target.brain_id, engine_path=target.engine_path,
            config=target_cfg, pointer=pointer, native_identity=body["nativeIdentity"])
        with patch.object(fixture.PR, "construct_unpublished_brain_host", return_value=(private, private_root)):
            issued, modules = restore.construct_for(target)
        self.attach(target, issued, modules)
        target._trainable_modules = lambda: tuple(getattr(target, name) for name in S.H.MODULE_NAMES)
        target.parameter_checksum = lambda: S.F.ultra_native_checksum((*target._trainable_modules(), target.memory), reserve=target._reserve_core_diagnostic_state)
        T.restore_geometry_timeline(target, body["ultra_geometry_timeline"], restore_plan=restore)
        restored = S.C.owned_complete_state(target)
        state = restored.host_store.load(pointer, lazy=True)
        S.C.restore_complete_components(target, state, plan=restore, owner=restored)
        self.assertEqual(target.parameter_checksum(), state["binding"]["parameterChecksum"])
        self.assertEqual((target.config.d_model, target.config.n_heads), (4, 2))
        self.assertEqual(target.config.native_architecture, birth)
        self.assertEqual(target.replay.checkpoint(), raw_replay)
        self.assertEqual(target.paged_working_memory.checkpoint(), raw_working)
        self.assertEqual(target.replay[0].tolist(), [1., -0., 0., 0.])
        self.assertEqual(target.paged_working_memory.read(page, touch=False)[0].tolist(), [.25, .75, 0., 0.])
        self.assertEqual(target.working_memory[0].shape, (4,))
        restore.finish()

