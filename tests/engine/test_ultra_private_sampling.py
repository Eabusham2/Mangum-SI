"""Actual tiny native MCP method and private owners, no brain constructor."""
import importlib
import json
import hashlib
import unittest
from unittest.mock import patch

from . import test_ultra_native_training as F

torch = F.torch
M = importlib.import_module(F.PACKAGE + ".mcp_sampling")
I = importlib.import_module(F.PACKAGE + ".generation_invocation")
P = importlib.import_module(F.PACKAGE + ".ultra_private_sampling")
TK = importlib.import_module(F.PACKAGE + ".tokenizer")


class Cases(unittest.TestCase):
    setUp = F.UltraNativeTrainingTests.setUp
    cleanup = F.UltraNativeTrainingTests.cleanup
    host = F.UltraNativeTrainingTests.host

    def source(self, host):
        from types import SimpleNamespace
        root = torch.nn.Module()
        decoder = object.__new__(F.N.OmniDecoder)
        torch.nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(seed=41, hardware_tier="ultra-workstation", d_model=1, idea_dim=1,
            d_ff=2, n_layers=0, n_heads=1, vocab_size=261, max_seq_len=12,
            gradient_checkpointing=False)
        decoder.native_core_pager = None
        decoder.embedding = F.N.PackedAdaptiveTernaryEmbedding(261, 1)
        decoder.global_workspace = F.N.GlobalWorkspace(1, 8, iterations=1)
        decoder.workspace_strength = F.N.PackedAdaptiveTernaryScalar(.12, digits=2)
        decoder.memory_strength = F.N.PackedAdaptiveTernaryScalar(.15, digits=2)
        decoder.memory_projection = F.N.PackedAdaptiveBitLinear(1, 1)
        decoder.final_norm = F.N.RMSNorm(1)
        decoder.language_head = F.N.PackedAdaptiveBitLinear(1, 261)
        decoder.action_policy = F.N.PackedAdaptiveBitLinear(1, 3)
        decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
        decoder._ultra_cortical_region = host.backend.construct_cortical_region(1)
        root.decoder = decoder
        root.memory_bridge = F.N.PackedAdaptiveBitLinear(16, 1)
        root.idea_adapter = torch.nn.Sequential(F.N.PackedAdaptiveBitLinear(1, 2), torch.nn.SiLU(), F.N.PackedAdaptiveBitLinear(2, 1))
        root.router = F.S.AssociativeSpikingRouter(1, 2)
        root.liquid = F.Liquid.LiquidController(1)
        if getattr(self, "media_kind", None) == "image":
            Q = importlib.import_module(F.PACKAGE + ".modalities")
            RG = importlib.import_module(F.PACKAGE + ".ultra_native_regional")
            hub = object.__new__(Q.ModalityHub)
            torch.nn.Module.__init__(hub)
            hub.config = SimpleNamespace(image_enabled=True, vision_enabled=False, audio_enabled=False, video_enabled=False)
            hub.image = Q.TinyImageImagination(1, 8, 2)
            hub.imagination_selector = F.N.PackedAdaptiveBitLinear(1, 3)
            hub.ultra_regional = RG.UltraRegionalHeads(1, 2, F.N.ACTION_KINDS, backend=host.backend)
            hub.image.ultra_regional = hub.ultra_regional
            root.modalities = hub
        else:
            root.modalities = F.N.PackedAdaptiveBitLinear(1, 1)
        root.memory = F.NC.construct_native_substrate(F.V.NeuralSubstrate, (16,), {"seed": 41})
        return root

    def brain(self):
        with patch.object(F.B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor")), \
                patch.object(F.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor")):
            brain = F.UltraNativeTrainingTests.brain(self)
        brain.tokenizer = TK.ByteTokenizer()
        brain.brain_id = "native-mcp-fixture"
        brain.config.working_memory_slots, brain.config.temperature, brain.config.top_k = 4, .65, 1
        if getattr(self, "media_kind", None) == "image":
            brain.config.image_enabled, brain.config.vision_enabled = True, False
            brain.config.audio_enabled, brain.config.video_enabled = False, False
            brain.config.image_size = 8
        brain.decoder.last_generation_observations = [{"main": "never feed this into private MCP"}]
        brain.decoder.last_region_activity = {"main": "keep original object"}
        return brain

    def request(self, brain):
        raw = json.dumps(dict(format=M.FORMAT, brainId=brain.brain_id, requestId="private-read",
            messages=[dict(role="user", content=dict(type="text", text="a"))], maxTokens=1))
        return M.parse_approved_sampling(dict(brainId=brain.brain_id, requestId="private-read",
            inputSha256=hashlib.sha256(raw.encode()).hexdigest(), approvedInputJson=raw))

    def forbidden_global_rng(self, stack):
        for owner, names in ((torch.random, ("get_rng_state", "set_rng_state")),
                (M.random, ("getstate", "setstate")),
                (torch.cuda, ("get_rng_state_all", "set_rng_state_all")),
                (torch.mps, ("get_rng_state", "set_rng_state"))):
            for name in names:
                stack.enter_context(patch.object(owner, name, side_effect=AssertionError("process-global RNG transaction")))

    def test_actual_native_mcp_reply_keeps_main_activity_parameters_and_private_rng(self):
        from contextlib import ExitStack
        brain = self.brain()
        domain = brain._ultra_native_host.result.registry_domain
        checksum = F.F.ultra_native_checksum((*tuple(brain._trainable_modules()), brain.memory))
        private_rng, global_rng = domain.generator.get_state().clone(), torch.get_rng_state().clone()
        memory, liquid, membrane = brain.memory, brain.liquid_state, brain.router.population.membrane
        liquid_bits, membrane_bits = liquid.clone(), membrane.clone()
        observations, regional = brain.decoder.last_generation_observations, brain.decoder.last_region_activity
        modes = [(module, module.training) for module in brain._ultra_native_host.result.module.modules()]
        with ExitStack() as stack:
            self.forbidden_global_rng(stack)
            result = M.sample_native_mcp(brain, self.request(brain))
        self.assertTrue(result["privateWorkspace"])
        self.assertFalse(result["parametersMutated"])
        self.assertIn(result["stopReason"], ("maxTokens", "endTurn"))
        self.assertIs(brain.memory, memory)
        self.assertIs(brain.liquid_state, liquid)
        self.assertIs(brain.router.population.membrane, membrane)
        torch.testing.assert_close(liquid, liquid_bits, rtol=0, atol=0)
        torch.testing.assert_close(membrane, membrane_bits, rtol=0, atol=0)
        self.assertIs(brain.decoder.last_generation_observations, observations)
        self.assertIs(brain.decoder.last_region_activity, regional)
        self.assertTrue(all(module.training == mode for module, mode in modes))
        self.assertTrue(torch.equal(domain.generator.get_state(), private_rng))
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))
        self.assertEqual(F.F.ultra_native_checksum((*tuple(brain._trainable_modules()), brain.memory)), checksum)
        self.assertEqual(domain.execution_status()["activeReadLeases"], 0)
        self.assertNotIn(P._ACTIVE, brain.__dict__)

    def test_fresh_metadata_control_observer_restore_and_recursive_refusal_on_exception(self):
        brain = self.brain()
        original_memory, original = brain.memory, brain.liquid_state
        original_observations = brain.decoder.last_generation_observations
        observer = object()
        brain.router.population._native_spike_observer = observer
        with self.assertRaisesRegex(RuntimeError, "private failure"):
            with M.private_sampling_activity(brain) as private:
                self.assertIs(brain.memory, original_memory)
                self.assertIs(private.memory.source, original_memory)
                self.assertIsNot(brain.liquid_state, original)
                self.assertFalse(hasattr(brain.decoder, "last_generation_observations"))
                self.assertIs(I.current_generation_invocation(), private.invocation)
                self.assertIsNone(brain.router.population._native_spike_observer)
                brain.liquid_state.add_(7)
                brain.decoder.last_generation_observations = ["private only"]
                with self.assertRaisesRegex(RuntimeError, "recursively"):
                    with M.private_sampling_activity(brain):
                        self.fail("recursive entry")
                raise RuntimeError("private failure")
        self.assertIs(brain.liquid_state, original)
        self.assertTrue(torch.equal(original, torch.zeros_like(original)))
        self.assertIs(brain.decoder.last_generation_observations, original_observations)
        self.assertIs(brain.router.population._native_spike_observer, observer)
        self.assertIsNone(I.current_generation_invocation())
        self.assertNotIn(P._ACTIVE, brain.__dict__)

    def test_failed_private_activity_retirement_restores_main_and_keeps_retry_owner(self):
        brain = self.brain()
        original = brain.liquid_state
        class Retirement:
            fail = True
            def close(self):
                if self.fail:
                    raise OSError("private activity retirement")
        activity = Retirement()
        with self.assertRaises(P.UltraPrivateSamplingCleanupError) as caught:
            with M.private_sampling_activity(brain):
                brain.decoder.last_generation_ultra_activity = activity
        owner = caught.exception.retirement_owner
        self.assertIn(owner, P._RETAINED_FRAMES)
        self.assertIs(brain.liquid_state, original)
        self.assertNotIn(P._ACTIVE, brain.__dict__)
        self.assertFalse(hasattr(brain.decoder, "last_generation_ultra_activity"))
        activity.fail = False
        owner.close()
        self.assertNotIn(owner, P._RETAINED_FRAMES)

    def test_admission_callback_cannot_start_recursive_private_activity(self):
        brain = self.brain()
        original = brain.resource_policy.reserve_ram
        attempted = []
        def reserve(size, purpose):
            if purpose == "Ultra private native MCP activity":
                attempted.append(True)
                with self.assertRaisesRegex(RuntimeError, "recursively"):
                    with M.private_sampling_activity(brain):
                        self.fail("quota callback entered private activity")
            return original(size, purpose)
        with patch.object(brain.resource_policy, "reserve_ram", reserve):
            with M.private_sampling_activity(brain):
                pass
        self.assertEqual(attempted, [True])
        self.assertNotIn(P._ACTIVE, brain.__dict__)

    def test_actual_inline_image_conditions_private_native_reply_without_learning(self):
        import base64
        import io
        from contextlib import ExitStack
        from PIL import Image
        self.media_kind = "image"
        brain = self.brain()
        encoded = io.BytesIO()
        Image.new("RGB", (2, 2), (30, 80, 120)).save(encoded, format="PNG")
        raw = json.dumps(dict(format=M.FORMAT, brainId=brain.brain_id, requestId="private-image",
            messages=[dict(role="user", content=[dict(type="text", text="a"), dict(type="image", mimeType="image/png",
                data=base64.b64encode(encoded.getvalue()).decode())])], maxTokens=1))
        request = M.parse_approved_sampling(dict(brainId=brain.brain_id, requestId="private-image",
            inputSha256=hashlib.sha256(raw.encode()).hexdigest(), approvedInputJson=raw))
        checksum = F.F.ultra_native_checksum((*tuple(brain._trainable_modules()), brain.memory))
        domain = brain._ultra_native_host.result.registry_domain
        rng = domain.generator.get_state().clone()
        with ExitStack() as stack:
            self.forbidden_global_rng(stack)
            result = M.sample_native_mcp(brain, request)
        receipt = result["mediaInput"][0]
        self.assertTrue(receipt["nativeSensory"] and receipt["wholeInputTraversed"])
        self.assertEqual(receipt["sourceSha256"], hashlib.sha256(encoded.getvalue()).hexdigest())
        self.assertEqual(F.F.ultra_native_checksum((*tuple(brain._trainable_modules()), brain.memory)), checksum)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        self.assertEqual(domain.execution_status()["activeReadLeases"], 0)


if __name__ == "__main__":
    unittest.main()
