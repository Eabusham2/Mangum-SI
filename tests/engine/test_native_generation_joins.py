"""Constructor-free native generation seams, never a brain/media generation.

Renderers and device RNG providers are inert mocks. The only real tensors are
tiny CPU DATA used for routing, packed coefficients, and primitive loss math.
"""
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "native_generation_join_fixture"
namespace = ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
M = importlib.import_module(PACKAGE + ".modalities")
C = importlib.import_module(PACKAGE + ".connected_regions")
R = importlib.import_module(PACKAGE + ".media_randomness")
B = importlib.import_module(PACKAGE + ".basic_media_learning")
S = importlib.import_module(PACKAGE + ".speech_training")
G = importlib.import_module(PACKAGE + ".media_canvas_generation")
T = importlib.import_module(PACKAGE + ".basic_tables")
U = importlib.import_module(PACKAGE + ".ultra_native_modality_table")


class NativeGenerationJoinCases(unittest.TestCase):
    def selector(self):
        return SimpleNamespace(imagination_logits=Mock(return_value=torch.tensor([[1., 2., 3.]])))

    def test_explicit_empty_enabled_set_never_reenables_an_imagination_region(self):
        idea = torch.tensor([[.25, -.5]])
        for hub_type in (M.ModalityHub, C.ConnectedModalityHub):
            for enabled in ([], (), set()):
                with self.subTest(hub=hub_type.__name__, enabled=type(enabled).__name__):
                    with self.assertRaisesRegex(ValueError, "no imagination modality"):
                        hub_type.select_imagination(self.selector(), idea, enabled=enabled)

    def test_default_and_explicit_imagination_routes_use_same_learned_logits(self):
        idea = torch.tensor([[.25, -.5]])
        for hub_type in (M.ModalityHub, C.ConnectedModalityHub):
            value, probabilities = hub_type.select_imagination(self.selector(), idea)
            self.assertEqual(value, "video"); self.assertGreater(probabilities["video"], probabilities["audio"])
            value, probabilities = hub_type.select_imagination(self.selector(), idea, enabled=["image"])
            self.assertEqual(value, "image"); self.assertEqual(probabilities, {"image": 1., "audio": 0., "video": 0.})

    def test_connected_generation_uses_and_retires_the_canonical_home_rng_even_on_failure(self):
        idea = torch.tensor([[.25, -.5]])
        generator, output, events = object(), object(), []
        @contextmanager
        def lifetime(value):
            self.assertIs(value, generator); events.append("enter")
            try: yield value
            finally: events.append("retire")
        for failure in (False, True):
            with self.subTest(failure=failure):
                events.clear()
                render = Mock(return_value=output, side_effect=RuntimeError("inert renderer failure") if failure else None)
                hub = SimpleNamespace(eval=Mock(), _generate=render)
                with patch.object(R, "media_generator", return_value=generator) as draw, \
                        patch.object(R, "media_generator_lifetime", lifetime):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, "inert renderer failure"):
                            C.ConnectedModalityHub.generate(hub, "audio", idea, seed=23)
                    else: self.assertIs(C.ConnectedModalityHub.generate(hub, "audio", idea, seed=23), output)
                self.assertEqual(events, ["enter", "retire"])
                hub.eval.assert_called_once(); self.assertEqual(draw.call_args.args, (idea.device, 23))
                self.assertTrue(callable(draw.call_args.kwargs["cancelled"]))
                render.assert_called_once_with("audio", idea, generator, preview_callback=None, cancel_check=None, maximum_previews=None)

    def test_single_hub_dispatch_preserves_idea_seed_and_preview_contract_for_every_native_output(self):
        idea, generator, output = torch.tensor([[.25, -.5]]), object(), object()
        preview, cancelled = Mock(), lambda: False
        for modality in M.IMAGINATION_MODALITIES:
            renderers = {name: SimpleNamespace(generate=Mock(return_value=output)) for name in M.IMAGINATION_MODALITIES}
            hub = SimpleNamespace(eval=Mock(), **renderers)
            with patch.object(M, "media_generator", return_value=generator) as draw, \
                    patch.object(M, "media_generator_lifetime", side_effect=lambda value: _inert_lifetime(value)):
                self.assertIs(M.ModalityHub.generate(hub, modality, idea, seed=31, preview_callback=preview,
                    cancel_check=cancelled, maximum_previews=None), output)
            draw.assert_called_once(); self.assertEqual(draw.call_args.args, (idea.device, 31))
            renderers[modality].generate.assert_called_once_with(idea, generator, preview_callback=preview,
                cancel_check=cancelled, maximum_previews=None)
            for other in set(M.IMAGINATION_MODALITIES) - {modality}: renderers[other].generate.assert_not_called()

    def test_cancelled_connected_generation_does_not_allocate_rng_or_call_a_renderer(self):
        hub = SimpleNamespace(eval=Mock(), _generate=Mock())
        with patch.object(R, "media_generator", side_effect=AssertionError("cancelled work allocated a device RNG")) as draw:
            with self.assertRaises(M.ModalityGenerationCancelled):
                C.ConnectedModalityHub.generate(hub, "image", torch.ones(1, 2), cancel_check=lambda: True)
        draw.assert_not_called(); hub._generate.assert_not_called()

    def test_paired_speech_uses_native_media_rng_lifetime_not_a_raw_device_generator(self):
        idea = SimpleNamespace(device=torch.device("mps"))  # Metadata only; no MPS allocation.
        target = torch.tensor([[1., .5, 0., 0.]])
        prediction = torch.tensor([[0., .5, 100., 100.]], requires_grad=True)
        generator, events = object(), []
        codec = SimpleNamespace(generate=Mock(return_value=prediction))
        @contextmanager
        def lifetime(value):
            self.assertIs(value, generator); events.append("enter")
            try: yield value
            finally: events.append("retire")
        raw = Mock(side_effect=AssertionError("raw device RNG bypassed native ownership"))
        with patch.object(S, "torch", SimpleNamespace(Generator=raw)), \
                patch.object(S, "require_parser_resources"), patch.object(B, "basic_speech_working_bytes", return_value=1024), \
                patch.object(B, "basic_speech_generator", return_value=NotImplemented), \
                patch.object(R, "media_generator", return_value=generator) as draw, patch.object(R, "media_generator_lifetime", lifetime):
            loss = S.paired_speech_waveform_loss(codec, idea, target, 2, seed=(1 << 35) + 17)
        self.assertEqual(float(loss.detach()), .5); self.assertTrue(loss.requires_grad)
        self.assertEqual(events, ["enter", "retire"]); raw.assert_not_called()
        draw.assert_called_once_with(idea.device, 17); codec.generate.assert_called_once_with(idea, generator)

    def test_basic_paired_speech_preserves_its_existing_issued_trial_generator(self):
        idea = torch.tensor([[.25, -.5]])
        generator = torch.Generator().manual_seed(41); before = generator.get_state().clone()
        prediction, target = torch.tensor([[.5, .5]], requires_grad=True), torch.zeros(1, 2)
        codec = SimpleNamespace(generate=Mock(return_value=prediction))
        with patch.object(S, "require_parser_resources"), patch.object(B, "basic_speech_working_bytes", return_value=1024), \
                patch.object(B, "basic_speech_generator", return_value=generator), \
                patch.object(R, "media_generator", side_effect=AssertionError("Basic trial RNG was replaced")):
            loss = S.paired_speech_waveform_loss(codec, idea, target, 2, seed=999)
        self.assertEqual(float(loss.detach()), .25); self.assertTrue(loss.requires_grad)
        self.assertTrue(torch.equal(before, generator.get_state())); codec.generate.assert_called_once_with(idea, generator)

    def test_ordinary_cpu_paired_speech_keeps_the_original_local_seed_and_global_rng(self):
        before = torch.get_rng_state().clone()
        codec = SimpleNamespace(generate=Mock(return_value=torch.zeros(1, 4)))
        idea, target = torch.ones(1, 2), torch.zeros(1, 4)
        with patch.object(S, "require_parser_resources"):
            S.paired_speech_waveform_loss(codec, idea, target, 4, seed=47)
        issued = codec.generate.call_args.args[1]
        reference = torch.Generator(device="cpu").manual_seed(47)
        self.assertIs(type(issued), torch.Generator)
        self.assertTrue(torch.equal(issued.get_state(), reference.get_state()))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_paired_speech_retires_native_rng_when_the_actual_codec_raises(self):
        events, generator = [], object()
        @contextmanager
        def lifetime(value):
            self.assertIs(value, generator); events.append("enter")
            try: yield value
            finally: events.append("retire")
        codec = SimpleNamespace(generate=Mock(side_effect=RuntimeError("inert codec refusal")))
        with patch.object(S, "require_parser_resources"), patch.object(B, "basic_speech_working_bytes", return_value=1024), \
                patch.object(B, "basic_speech_generator", return_value=NotImplemented), \
                patch.object(R, "media_generator", return_value=generator), patch.object(R, "media_generator_lifetime", lifetime):
            with self.assertRaisesRegex(RuntimeError, "inert codec refusal"):
                S.paired_speech_waveform_loss(codec, torch.ones(1, 2), torch.zeros(1, 4), 4, seed=19)
        self.assertEqual(events, ["enter", "retire"])

    def plan(self, *, admitted=True):
        return SimpleNamespace(modality="audio", admitted=admitted, work_units=1, estimated_peak_memory_bytes=1024,
            estimated_peak_storage_bytes=512, useful_floor_met=True, as_dict=lambda: {"modality": "audio"})

    def scaled_hub(self):
        return SimpleNamespace(eval=Mock(), _admit_plan=M.ModalityHub._admit_plan,
            _unit_demand=lambda plan, stage, completed: M.MediaResourceDemand(modality=plan.modality, stage=stage,
                completed_units=completed, total_units=plan.work_units, working_bytes=plan.estimated_peak_memory_bytes,
                output_bytes=plan.estimated_peak_storage_bytes), _scaled_metadata=M.ModalityHub._scaled_metadata)

    def test_scaled_resource_refusal_precedes_any_canvas_or_decoder_work(self):
        hub, factory = self.scaled_hub(), Mock()
        for plan, watermark in ((self.plan(admitted=False), None), (self.plan(), lambda _demand: False)):
            with self.assertRaises(M.MediaResourcePause):
                M.ModalityHub.generate_scaled(hub, plan, torch.ones(1, 2), canvas_factory=factory, resource_watermark=watermark)
        hub.eval.assert_not_called(); factory.assert_not_called()

    def test_file_canvas_cancellation_after_last_unit_is_not_returned_as_completed_output(self):
        hub, cancelled = self.scaled_hub(), [False]
        def render(*_args): cancelled[0] = True; return object()
        with patch.object(G, "generate_file_canvas", side_effect=render):
            with self.assertRaises(M.ModalityGenerationCancelled):
                M.ModalityHub.generate_scaled(hub, self.plan(), torch.ones(1, 2),
                    canvas_factory=lambda *_args: object(), cancel_check=lambda: cancelled[0])

    def test_canvas_allocation_cancellation_never_enters_a_decoder(self):
        hub, cancelled = self.scaled_hub(), [False]
        def factory(*_args): cancelled[0] = True; return object()
        with patch.object(G, "generate_file_canvas", side_effect=AssertionError("cancelled canvas entered renderer")) as render:
            with self.assertRaises(M.ModalityGenerationCancelled):
                M.ModalityHub.generate_scaled(hub, self.plan(), torch.ones(1, 2), canvas_factory=factory,
                    cancel_check=lambda: cancelled[0])
        render.assert_not_called()

    def test_scaled_native_metadata_never_promotes_training_counts_to_quality_proof(self):
        hub, output = self.scaled_hub(), object()
        for steps, expected in ((0, "untrained-diagnostic"), (7, "trained-unverified-quality")):
            with patch.object(G, "generate_file_canvas", return_value=output):
                result = M.ModalityHub.generate_scaled(hub, self.plan(), torch.ones(1, 2), training_steps=steps,
                    canvas_factory=lambda *_args: object())
            self.assertIs(result.tensor, output)
            self.assertEqual(result.metadata["trainingState"], expected)
            self.assertFalse(result.metadata["semanticQualityClaimed"])
            self.assertEqual(result.metadata["trainingEvidence"], {"steps": steps, "owner": "same-brain-native-region"})

    def test_audio_codec_rejects_unissued_basic_or_foreign_codebook_substitutes(self):
        predicted = torch.zeros(1, 2, 3)
        foreign = SimpleNamespace(dimensions=2, scores=Mock(side_effect=AssertionError("foreign codec executed")))
        with self.assertRaisesRegex(ValueError, "incompatible shapes"):
            M._codec_token_logits(predicted, foreign)
        foreign.scores.assert_not_called()
        # An object with the right class name is not a Basic role/owner grant.
        unissued = object.__new__(T.BasicColumnCodebook); torch.nn.Module.__init__(unissued)
        with self.assertRaisesRegex(TypeError, "private constructor/role witness"):
            M._codec_token_logits(predicted, unissued)

    def test_saved_u8_media_coefficients_preserve_strength_resistance_and_independent_contacts(self):
        from safetensors.torch import load_file, save_file
        packed = torch.tensor([[0x66, 0x55], [0x99, 0x55]], dtype=torch.uint8)
        states = torch.tensor([[0xf9, 0x02, 0x01, 0x03, 0x0f], [0x00, 0x08, 0x00, 0x23, 0x01]], dtype=torch.uint8)
        records = (("p1", 0, 1, 2, 0xf2), ("p2", 1, 4, 0, 0x11))
        def read(codes, learned):
            owner = SimpleNamespace(_connection_state=learned,
                iter_parallel_connection_records=lambda **kw: (record for record in records if kw["start"] <= record[1] < kw["end"]))
            return M.PackedTernaryTable._column_tile(SimpleNamespace(projection=owner), codes, torch.arange(5), 0, 2)
        expected = torch.tensor([[10, 0], [3, 9], [2, 0], [0, 4], [0, -2]], dtype=torch.int64)
        self.assertTrue(torch.equal(read(packed, states), expected))
        with tempfile.TemporaryDirectory(prefix="omni-media-code-data-") as directory:
            path = Path(directory) / "coefficient-data.safetensors"
            save_file({"packed": packed, "state": states}, str(path))
            before = hashlib.sha256(path.read_bytes()).hexdigest(); restored = load_file(str(path))
            self.assertTrue(torch.equal(read(restored["packed"], restored["state"]), expected))
            self.assertTrue(all(value.dtype == torch.uint8 for value in restored.values()))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_ultra_code_column_reader_keeps26_strength_and_parallel_contributions_additive(self):
        values = ((26, -2, 0), (3, 4, -5))
        contacts = (SimpleNamespace(row=0, column=0, weight=5), SimpleNamespace(row=0, column=0, weight=-1),
            SimpleNamespace(row=1, column=2, weight=26))
        matrix = SimpleNamespace(contact=lambda row, column: SimpleNamespace(weight=values[row][column]),
            parallel=SimpleNamespace(iter_contacts=lambda: iter(contacts)))
        expected = torch.tensor([[30., 0., 30.], [3., 21., 3.]], dtype=torch.float64)
        self.assertTrue(torch.equal(U._columns(matrix, 0, 2, (0, 2, 0)), expected))

    def connected(self, modality):
        shape = {"image": (1, 3, 2, 2), "audio": (1, 4), "video": (1, 3, 2, 2, 2)}[modality]
        config = SimpleNamespace(image_size=2, audio_samples=4, video_frames=2)
        regions, renderers = [], []
        for constant in (2., 4.):
            values = torch.full(shape, constant)
            def render(_idea, _generator, *, preview_callback=None, _values=values, **_options):
                if preview_callback is not None: preview_callback(.5, _values)
                return _values
            renderer = Mock(side_effect=render); renderers.append(renderer)
            regions.append(SimpleNamespace(config=config, modalities=SimpleNamespace(**{modality: SimpleNamespace(generate=renderer)})))
        hub = SimpleNamespace(config=config, widths=(1, 1), selector=Mock(return_value=torch.zeros(1, 2)),
            connected_decoder=SimpleNamespace(regions=regions, workspace_exchange=Mock(side_effect=lambda value: value)),
            _resize=C.ConnectedModalityHub._resize)
        return hub, renderers

    def test_connected_outputs_use_every_preserved_parent_once_with_one_shared_rng(self):
        idea, generator = torch.tensor([[.25, -.5]]), object()
        for modality in M.IMAGINATION_MODALITIES:
            hub, renderers = self.connected(modality)
            with patch.object(C, "_admit") as admit:
                result = C.ConnectedModalityHub._generate(hub, modality, idea, generator)
            self.assertTrue(torch.equal(result, torch.full_like(result, 3.)))
            for index, renderer in enumerate(renderers):
                renderer.assert_called_once(); self.assertIs(renderer.call_args.args[1], generator)
                self.assertTrue(torch.equal(renderer.call_args.args[0], idea[:, index:index + 1]))
            self.assertEqual(admit.call_count, 2)

    def test_connected_cancellation_is_the_media_protocol_before_work_and_after_final_preview(self):
        hub, renderers = self.connected("audio")
        with self.assertRaises(M.ModalityGenerationCancelled):
            C.ConnectedModalityHub._generate(hub, "audio", torch.ones(1, 2), object(), cancel_check=lambda: True)
        for renderer in renderers: renderer.assert_not_called()
        hub, _renderers = self.connected("audio"); cancelled = [False]
        def preview(progress, _values):
            if progress == 1.: cancelled[0] = True
        with patch.object(C, "_admit"):
            with self.assertRaises(M.ModalityGenerationCancelled):
                C.ConnectedModalityHub._generate(hub, "audio", torch.ones(1, 2), object(), preview_callback=preview,
                    cancel_check=lambda: cancelled[0])


@contextmanager
def _inert_lifetime(value):
    yield value


if __name__ == "__main__": unittest.main()
