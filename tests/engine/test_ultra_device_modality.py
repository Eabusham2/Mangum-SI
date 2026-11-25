"""Actual tiny MPS table/media algorithms, no brain or model constructors."""
from __future__ import annotations

import importlib
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch

from . import test_ultra_device_resources as fixture
from . import test_ultra_native_device as native_fixture

A = importlib.import_module(fixture.PACKAGE + ".ultra_device_activity")
C = importlib.import_module(fixture.PACKAGE + ".ultra_connections")
T = importlib.import_module(fixture.PACKAGE + ".ultra_torch")
M = importlib.import_module(fixture.PACKAGE + ".modalities")
TABLE = importlib.import_module(fixture.PACKAGE + ".ultra_native_modality_table")
R = importlib.import_module(fixture.PACKAGE + ".media_randomness")
S = importlib.import_module(fixture.PACKAGE + ".ultra_device_sampling")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class DeviceModalityCases(unittest.TestCase):
    setUp = fixture.DeviceStorageCases.setUp
    cleanup = fixture.DeviceStorageCases.cleanup
    main_grant = fixture.DeviceStorageCases.main_grant

    def table(self, *, resources=True, learning_rate=0.):
        matrix = C.UltraConnectionMatrix.from_values(2, 3, [1, -1, 0, 1, 1, -1], [26, 2, 1, 3, 4, 5], [15, 0, 0, 0, 0, 0])
        matrix = matrix.with_parallel_contact(0, 0, sign=1, strength=5, resistance=3)
        owner = T.UltraTorchMatrixOwner("tiny-modality-table", matrix, scale=.25, learning_rate=learning_rate,
            resources=self.binding.hooks() if resources else None)
        table = object.__new__(M.PackedTernaryTable); torch.nn.Module.__init__(table)
        table.rows, table.dimensions = 3, 2
        table.projection = T.UltraPackedLinear(owner, bias=False)
        self.addCleanup(owner.close)
        return table, owner

    def gpu(self, value): return self.controller.from_cpu(value, device="mps", purpose="tiny codebook/media activity")

    def test_gpu_code_reads_distances_nearest_and_adjoint_do_not_use_cpu_float_executor(self):
        self.main_grant(); table, owner = self.table(); table.eval()
        weights = torch.tensor([[31., 3.], [-2., 4.], [0., -5.]]) * .25
        cpu = torch.tensor([[.25, -.5], [1., 2.]])
        expected_scores = 2. * cpu @ weights.T - weights.square().sum(-1)
        ids = self.gpu(torch.tensor([[2, 0, 2]], dtype=torch.int64))
        values = self.gpu(cpu).requires_grad_(True)
        with A.UltraDeviceActivity(self.controller), ExitStack() as stack:
            stack.enter_context(patch.object(TABLE, "_columns", side_effect=AssertionError("CPU floating code decode")))
            stack.enter_context(patch.object(TABLE, "_score_tile", side_effect=AssertionError("CPU neural distance executor")))
            selected = table(ids)
            scores = table.scores(values)
            nearest = table.nearest_indices(values)
            scores.sum().backward()
            self.assertTrue(self.controller.owns_storage(selected)); self.assertTrue(self.controller.owns_storage(scores))
            self.assertTrue(self.controller.owns_storage(values.grad)); self.assertTrue(self.controller.owns_storage(nearest))
        torch.testing.assert_close(selected.cpu(), weights[torch.tensor([[2, 0, 2]])], rtol=0, atol=0)
        torch.testing.assert_close(scores.cpu(), expected_scores, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(nearest.cpu(), expected_scores.argmax(-1), rtol=0, atol=0)
        torch.testing.assert_close(values.grad.cpu(), (2. * weights.sum(0)).expand_as(cpu), rtol=1e-6, atol=1e-6)

    def test_private_gpu_media_noise_and_codec_share_owned_rng_and_retire_each_unit(self):
        self.main_grant(); before = torch.get_rng_state().clone(); mps_before = torch.mps.get_rng_state().clone()
        logits = self.gpu(torch.tensor([[[.2, -.5, .9], [.3, .1, -.4]]]))
        with A.UltraDeviceActivity(self.controller):
            owners = []
            with S.device_sampling_scope(owners):
                scope = R.MediaRandomScope("mps")
                with scope.activate():
                    with R.media_generator_lifetime(R.media_generator("mps", 17)) as generator:
                        self.assertIs(type(generator.raw), S.UltraDeviceGenerator)
                        first = R.media_randn((1, 2), generator=generator, device="mps", dtype=torch.float32)
                        ids = R.media_codec_sample(logits, generator)
                        self.assertTrue(self.controller.owns_storage(first)); self.assertTrue(self.controller.owns_storage(ids))
                    self.assertFalse(owners)
                    self.assertEqual(scope.summary()["draws"], 2)
                    self.assertEqual(scope.summary()["generators"], 1)
                with R.media_generator_lifetime(R.media_generator("mps", 17)) as repeated:
                    second = R.media_randn((1, 2), generator=repeated, device="mps", dtype=torch.float32)
                    repeated_ids = R.media_codec_sample(logits, repeated)
                self.assertFalse(owners); self.assertTrue(torch.equal(first, second)); self.assertTrue(torch.equal(ids, repeated_ids))
        self.assertTrue(torch.equal(torch.get_rng_state(), before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))

    def test_selected_gpu_code_credit_reduces_on_device_and_matches_cpu_discrete_authority(self):
        self.main_grant(); table, owner = self.table(learning_rate=1.)
        reference, cpu_owner = self.table(resources=False, learning_rate=1.)
        ids = torch.tensor([0, 2, 0], dtype=torch.int64)
        gradient = torch.tensor([[1., 2.], [3., 4.], [-2., 1.]])
        TABLE.direct(reference, "learn-selected", ids, gradient)
        with A.UltraDeviceActivity(self.controller):
            TABLE.direct(table, "learn-selected", self.gpu(ids), self.gpu(gradient))
        self.assertEqual(owner.matrix.snapshot(), cpu_owner.matrix.snapshot())
        self.assertEqual(owner.get_extra_state()["eligibility"], cpu_owner.get_extra_state()["eligibility"])


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS is unavailable")
class NativeMediaGenerationCases(unittest.TestCase):
    setUp = native_fixture.NativeDeviceCases.setUp
    cleanup = native_fixture.NativeDeviceCases.cleanup
    main_grant = native_fixture.NativeDeviceCases.main_grant
    host = native_fixture.NativeDeviceCases.host

    @staticmethod
    def bare(kind):
        value = object.__new__(kind); torch.nn.Module.__init__(value); return value

    def denoiser(self):
        N = native_fixture.N
        value = self.bare(M.TernaryLatentTransformer)
        value.channels, value.max_tokens = 1, 1
        value.positions = M.PackedTernaryTable(1, 1, scale=.02)
        value.condition = N.PackedAdaptiveBitLinear(1, 1)
        value.diffusion_time = torch.nn.Sequential(N.PackedAdaptiveBitLinear(1, 1), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(1, 1))
        value.blocks = torch.nn.ModuleList()
        value.output_norm = torch.nn.LayerNorm(1, elementwise_affine=False)
        value.output = N.PackedAdaptiveBitLinear(1, 1)
        return value

    def quantizer(self, codes):
        value = self.bare(M.VectorQuantizer)
        value.codebook = M.PackedTernaryTable(codes, 1, scale=.08)
        return value

    def source(self, host):
        N = native_fixture.N
        root = torch.nn.Module()
        root.decoder = N.PackedAdaptiveBitLinear(1, 1)
        root.memory_bridge = N.PackedAdaptiveBitLinear(1, 1)
        root.idea_adapter = N.PackedAdaptiveBitLinear(1, 1)
        root.router = native_fixture.S.AssociativeSpikingRouter(1, 2)
        root.liquid = native_fixture.L.LiquidController(1)
        root.modalities = self.bare(M.ModalityHub)
        image = self.bare(M.TinyImageImagination)
        image.image_size, image.channels, image.latent_size = 4, 1, 1
        image.idea_projection = N.PackedAdaptiveBitLinear(1, 1)
        image.encoder_projection = N.PackedAdaptiveBitLinear(1, 1)
        image.denoiser, image.quantizer = self.denoiser(), self.quantizer(4)
        image.decoder = torch.nn.Sequential(N.PackedAdaptiveBitConvTranspose2d(1, 1, 2, stride=2),
            torch.nn.SiLU(), N.PackedAdaptiveBitConvTranspose2d(1, 3, 2, stride=2), torch.nn.Tanh())
        root.modalities.image = image
        audio = self.bare(M.TinyAudioCodec)
        audio.samples, audio.channels, audio.latent_samples = 4, 1, 1
        audio.idea_projection = N.PackedAdaptiveBitLinear(1, 1)
        audio.quantizer_a, audio.quantizer_b = self.quantizer(4), self.quantizer(3)
        audio.token_generator = self.denoiser()
        audio.decoder = torch.nn.Sequential(N.PackedAdaptiveBitConvTranspose1d(1, 1, 4, stride=4), torch.nn.Tanh())
        root.modalities.audio = audio
        video = self.bare(M.TinyVideoImagination)
        video.image_size, video.frames, video.channels, video.latent_size = 4, 1, 1, 1
        video.idea_projection = N.PackedAdaptiveBitLinear(1, 1)
        video.spatial = N.PackedAdaptiveBitConv3d(1, 1, 1)
        video.temporal = N.PackedAdaptiveBitConv3d(1, 1, 1)
        video.liquid_gate = self.bare(M.LiquidTemporalGate)
        video.liquid_gate.proposal = N.PackedAdaptiveBitLinear(2, 1)
        video.liquid_gate.time_constant = N.PackedAdaptiveBitLinear(2, 1)
        video.decoder = torch.nn.Sequential(N.PackedAdaptiveBitConvTranspose3d(1, 1, (1, 2, 2), stride=(1, 2, 2)),
            torch.nn.SiLU(), N.PackedAdaptiveBitConvTranspose3d(1, 3, (1, 2, 2), stride=(1, 2, 2)), torch.nn.Tanh())
        root.modalities.video = video
        root.memory = native_fixture.NC.construct_native_substrate(native_fixture.V.NeuralSubstrate, (16,), {"seed": 17})
        return root

    def test_actual_constructor_free_image_and_audio_generation_use_gpu_vq_and_private_rng(self):
        self.main_grant(); host = self.host()
        with patch.object(native_fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full model constructor forbidden")):
            root = host.build(lambda: self.source(host))
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        idea = adapter.allocator.from_cpu(torch.ones(1, 1), device="mps", purpose="tiny same-brain media idea")
        before, mps_before = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        previews = []
        def preview(progress, value):
            self.assertIsNone(A.current_device_activity())
            self.assertEqual(value.device.type, "mps"); self.assertTrue(adapter.allocator.owns_storage(value))
            previews.append(progress)
        with patch.object(TABLE, "_columns", side_effect=AssertionError("CPU float codebook executor")), \
                patch.object(TABLE, "_score_tile", side_effect=AssertionError("CPU float distance executor")):
            image = native_fixture.APP._call_in_host(adapter, root.modalities.generate, ("image", idea),
                {"seed": 41, "preview_callback": preview, "maximum_previews": 1, "cancel_check": lambda: False})
            audio = native_fixture.APP._call_in_host(adapter, root.modalities.generate, ("audio", idea),
                {"seed": 41, "preview_callback": preview, "maximum_previews": 1, "cancel_check": lambda: False})
        self.assertEqual(tuple(image.shape), (1, 3, 4, 4)); self.assertEqual(tuple(audio.shape), (1, 4))
        self.assertEqual(image.device.type, "mps"); self.assertEqual(audio.device.type, "mps")
        self.assertTrue(previews); self.assertIsNone(A.current_device_activity())
        self.assertTrue(torch.equal(torch.get_rng_state(), before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))
        with self.assertRaises(M.ModalityGenerationCancelled):
            native_fixture.APP._call_in_host(adapter, root.modalities.generate, ("image", idea), {"seed": 41, "cancel_check": lambda: True})

    def test_actual_constructor_free_video_generation_and_late_cancel_retire_private_rng(self):
        self.main_grant(); host = self.host(); root = host.build(lambda: self.source(host))
        adapter = native_fixture.D.UltraNativeDeviceAdapter(host).prepare()
        idea = adapter.allocator.from_cpu(torch.ones(1, 1), device="mps", purpose="tiny same-brain video idea")
        before, mps_before = torch.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        video = native_fixture.APP._call_in_host(adapter, root.modalities.generate, ("video", idea), {"seed": 71})
        self.assertEqual(tuple(video.shape), (1, 3, 1, 4, 4)); self.assertEqual(video.device.type, "mps")
        stopped, seen = [False], []
        def preview(progress, value):
            self.assertIsNone(A.current_device_activity()); stopped[0] = True; seen.append(progress)
        with self.assertRaises(M.ModalityGenerationCancelled):
            native_fixture.APP._call_in_host(adapter, root.modalities.generate, ("video", idea),
                {"seed": 71, "preview_callback": preview, "cancel_check": lambda: stopped[0]})
        self.assertEqual(len(seen), 1); self.assertIsNone(A.current_device_activity())
        self.assertTrue(torch.equal(torch.get_rng_state(), before)); self.assertTrue(torch.equal(torch.mps.get_rng_state(), mps_before))


if __name__ == "__main__": unittest.main()
