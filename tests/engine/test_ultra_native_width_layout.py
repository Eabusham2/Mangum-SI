"""Actual tiny six-root coordinate plans; full decoder/brain ctors forbidden."""
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_ultra_native_construction as fixture

torch, nn, N = fixture.torch, fixture.nn, fixture.N
P = fixture.PACKAGE
W = importlib.import_module(P + ".ultra_native_width_layout")
M = importlib.import_module(P + ".modalities")
L = importlib.import_module(P + ".liquid")
B = importlib.import_module(P + ".brain")


class NativeWidthLayoutTests(unittest.TestCase):
    setUp = fixture.DirectConstructionCases.setUp
    cleanup = fixture.DirectConstructionCases.cleanup
    backend = fixture.DirectConstructionCases.backend
    build = fixture.DirectConstructionCases.build

    def source(self, backend, *, width=2, heads=1, mode="cfc"):
        cfg = SimpleNamespace(seed=17, hardware_tier="ultra-workstation", d_model=width, idea_dim=width,
            d_ff=width * 2, n_heads=heads, max_seq_len=16, vocab_size=261, working_memory_slots=8,
            liquid_steps=1, liquid_mode=mode, dropout=0., modality_channels=2, image_size=8, audio_samples=16, video_frames=2)
        root = nn.Module()
        decoder = object.__new__(N.OmniDecoder); nn.Module.__init__(decoder)
        decoder.config, decoder.native_core_pager = cfg, None
        decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, width, padding_idx=0)
        decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
        decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12), N.PackedAdaptiveTernaryScalar(.15)
        decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
        decoder.blocks = nn.ModuleList((N.DecoderBlock(cfg),))
        decoder.final_norm, decoder.language_head = N.RMSNorm(width), N.PackedAdaptiveBitLinear(width, 261)
        decoder.action_policy, decoder.internal_action_policy = N.ActionPolicyHead(width), N.ActionPolicyHead(width)
        decoder.tool_route_head, decoder.action_argument_head = N.ToolRouteHead(width), N.ActionArgumentHead(width)
        decoder.experts, decoder.expert_prototypes = nn.ModuleList(), nn.ModuleList()
        decoder._ultra_cortical_region = backend.construct_cortical_region(width)
        root.decoder = decoder
        root.memory_bridge = N.PackedAdaptiveBitLinear(16, width, bias=True)
        root.idea_adapter = nn.Sequential(N.PackedAdaptiveBitLinear(width, 2 * width, bias=True), nn.SiLU(),
            N.PackedAdaptiveBitLinear(2 * width, width, bias=True))
        root.router, root.liquid = fixture.S.AssociativeSpikingRouter(width, 2), L.LiquidController(width, mode=mode)
        root.modalities = M.ModalityHub(cfg)
        return root

    def forest(self, **settings):
        backend = self.backend(metadata_budget_bytes=8 * 1024 * 1024, auxiliary_budget_bytes=2 * 1024 * 1024)
        with patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden")), \
                patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(B.AdaptiveBrain, "load", side_effect=AssertionError("brain load forbidden")):
            return self.build(backend, lambda: self.source(backend, **settings))

    def test_actual_six_root_plan_covers_all_owners_and_segmented_neural_schema_axes_without_mutating_source(self):
        result = self.forest()
        root, process = result.module, torch.get_rng_state().clone()
        before = tuple(owner.generation_signature() for owner in result.owners)
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        self.assertEqual(len(plan.projections), len(result.owners))
        self.assertTrue(any(item.changed for item in plan.projections))
        by_path = {item.path: item for item in plan.projections}
        self.assertEqual(by_path["decoder.blocks.0.attention.qkv"].row_segments, ((0, 0, 2), (2, 4, 2), (4, 8, 2)))
        self.assertEqual(by_path["decoder.action_argument_head.condition"].column_segments, ((0, 0, 2), (2, 4, 1024)))
        self.assertEqual(by_path["modalities.ultra_regional.heads.transition"].column_segments, ((0, 0, 2), (2, 4, 2), (4, 8, 2), (6, 12, 2)))
        self.assertEqual(by_path["decoder.embedding"].zero_new_rows, (0,))
        self.assertFalse(by_path["modalities.vision.features.0"].changed)
        self.assertEqual(tuple(owner.generation_signature() for owner in result.owners), before)
        self.assertEqual(root.decoder.config.d_model, 2)
        self.assertTrue(torch.equal(process, torch.get_rng_state()))

    def test_head_repartition_retains_all_packed_geometry_and_names_only_real_attention_heads(self):
        result = self.forest(width=4)
        plan = W.plan_single_width(result.module, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        self.assertFalse(any(item.changed for item in plan.projections))
        self.assertEqual(len(plan.rotary), 1)
        self.assertEqual(plan.rotary[0][2], 2)
        self.assertFalse(plan.public()["functionPreserved"])

    def test_native_width_rejects_lossy_shrink_or_invalid_head_shape_before_any_owner_change(self):
        result = self.forest(width=4)
        before = tuple(owner.generation_signature() for owner in result.owners)
        with self.assertRaisesRegex(W.UltraWidthLayoutError, "lossy narrowing"):
            W.plan_single_width(result.module, {"d_model": 2, "idea_dim": 2, "d_ff": 8, "n_heads": 1})
        with self.assertRaisesRegex(W.UltraWidthLayoutError, "even divisible"):
            W.plan_single_width(result.module, {"d_model": 6, "idea_dim": 6, "d_ff": 8, "n_heads": 2})
        self.assertEqual(tuple(owner.generation_signature() for owner in result.owners), before)

    def test_actual_ltc_source_controls_are_preserved_and_new_rows_use_native_initial_levels(self):
        result = self.forest(mode="ltc")
        plan = W.plan_single_width(result.module, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 1})
        by_path = {item.path: item for item in plan.projections}
        self.assertEqual(by_path["liquid.cell.leak_logit"].initial_level, -1)
        self.assertEqual(by_path["liquid.cell.capacitance_logit"].initial_level, 0)


if __name__ == "__main__": unittest.main()
