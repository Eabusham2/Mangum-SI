"""Bounded actual native16 birth/pager helpers; no full brain/decoder ctor."""
import ast
import gc
import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from typing import Any, Dict, Optional
from unittest.mock import patch

import torch

from test_standard_regional import PACKAGE, Ledger, N

F = importlib.import_module(PACKAGE + ".standard_native_factory")
A = importlib.import_module(PACKAGE + ".standard_native_architecture")
P = importlib.import_module(PACKAGE + ".native_core_paging")
C = importlib.import_module(PACKAGE + ".config")
Q = importlib.import_module(PACKAGE + ".modalities")


class BrainShell(SimpleNamespace):
    """Weak-referenceable shell; never calls the full brain constructor."""


def descriptor():
    return A.make_standard_native_architecture({"dModel": 4, "layers": 1, "feedForward": 8, "nHeads": 1,
        "vsaDimensions": 16, "routerNeurons": 2, "modalityChannels": 2, "imageSize": 8, "audioSamples": 4,
        "videoFrames": 2, "workingMemoryItems": 8, "workspaceLatents": 8, "vocabSize": 261,
        "liquidMode": "cfc"}, "micro", {"routerStorageLayout": "block-sparse-v1"})


class StandardNativeFactoryCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix="omni-standard-birth-components-")
        self.addCleanup(self.temp.cleanup)
        self.ledger = Ledger()
        self.pager = P.NativeCorePager(Path(self.temp.name) / "native", cpu_hot_bytes=1024 ** 2)
        self.addCleanup(self.pager.close)
        self.roots = []
        self.addCleanup(self.retire)
        self.forbid = patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder construction forbidden"))
        self.forbid.start(); self.addCleanup(self.forbid.stop)

    def retire(self):
        for root in self.roots:
            owner = root.decoder._modules.get("standard_regional")
            if owner is not None:
                owner.retry_cleanup(); owner.close()
        self.assertEqual(self.ledger.held, {})

    def shell(self, selected=None):
        config = SimpleNamespace(native_architecture=selected, d_model=4, idea_dim=4, modality_channels=2, seed=7)
        decoder = torch.nn.Module()
        decoder.config, decoder.native_core_pager = config, self.pager
        root = BrainShell(config=config, decoder=decoder, core_pager=self.pager,
            resource_policy=SimpleNamespace(reserve_ram=self.ledger.reserve), device=torch.device("cpu"), _connected_regions=None)
        # Actual hub/component identities only; this constructor-path fixture
        # deliberately does not construct a whole modality hub or decoder.
        hub = object.__new__(Q.ModalityHub); torch.nn.Module.__init__(hub)
        hub.config = config
        for name, kind in (("vision", Q.TinyVisionEncoder), ("image", Q.TinyImageImagination),
                ("audio", Q.TinyAudioCodec), ("video", Q.TinyVideoImagination)):
            component = object.__new__(kind); torch.nn.Module.__init__(component)
            setattr(hub, name, component)
        root.modalities = hub
        self.roots.append(root)
        return root

    def make(self):
        root = self.shell(descriptor())
        with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
            owner = F.construct_standard_regional(root, generator=generator)
        self.pager.bind_names((("decoder.", root.decoder),))
        return root, owner

    def test_actual_paged_birth_keeps_explicit_native16_owners_private_rng_and_shared_pager(self):
        before = torch.random.get_rng_state().clone()
        root, owner = self.make()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        projections = [node for node in owner.modules() if type(node) is N.PackedAdaptiveBitLinear]
        self.assertEqual(len(projections), 21)
        self.assertTrue(all(node._native_core_pager is self.pager for node in projections))
        self.assertEqual(list(owner.parameters()), [])
        sensory_ids = {id(node) for node in owner.sensory.heads.values()}
        self.assertTrue(all(node._packed_forward_scale.item() == .5 for node in projections if id(node) not in sensory_ids))
        for name in ("vision", "image", "audio", "video"):
            self.assertIs(Q.sensory_feedback_for(getattr(root.modalities, name)), owner.sensory)
        pager = SimpleNamespace(admit_compute=lambda *_args, **_kwargs: None)
        F.bind_standard_working_pager(root.decoder, pager)
        self.assertIs(owner.working_pager, pager)
        self.assertIs(root.decoder.standard_regional, owner)

    def test_old_birth_is_noop_and_foreign_or_duplicate_construction_cannot_reset_learned_owners(self):
        old = self.shell()
        before = torch.random.get_rng_state().clone()
        with F.standard_native_initialization(old.config) as generator:
            self.assertIsNone(generator)
            self.assertIsNone(F.construct_standard_regional(old, generator=generator))
        self.assertEqual(old.decoder._modules, {})
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        root = self.shell(descriptor())
        with F.standard_native_initialization(root.config) as generator:
            with self.assertRaisesRegex(ValueError, "construction"):
                F.construct_standard_regional(root, generator=generator)
        self.assertEqual(self.ledger.held, {})
        root, owner = self.make()
        with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
            with self.assertRaisesRegex(ValueError, "construction"):
                F.construct_standard_regional(root, generator=generator)
        self.assertIs(root.decoder.standard_regional, owner)

    @torch.no_grad()
    def test_unload_refuses_live_frontier_and_retries_exact_retirement_instead_of_discarding_it(self):
        root, owner = self.make()
        frontier = owner.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        try:
            with self.assertRaisesRegex(RuntimeError, "live private frontiers"):
                F.close_standard_regional(root)
            self.assertIsNotNone(frontier.activity)
            self.assertIs(root.decoder.standard_regional, owner)
        finally:
            frontier.close()
        gc.collect()
        self.ledger.release_fault = True
        with self.assertRaises(RuntimeError):
            F.close_standard_regional(root)
        self.assertTrue(self.ledger.held)
        self.ledger.release_fault = False
        F.close_standard_regional(root)
        self.assertEqual(self.ledger.held, {})

    def test_public_build_cannot_turn_partial_descriptor_into_runtime_acceptance(self):
        with self.assertRaisesRegex(ValueError, "not available yet"):
            C.OmniConfig.from_external({"hardwareTier": "micro"}, native_architecture=descriptor())
        bad = descriptor(); bad["regional"]["version"] = True
        with self.assertRaises(ValueError):
            A.validate_standard_native_architecture(bad)

    @torch.no_grad()
    def test_actual_native16_sensory_preserves_position_time_and_shared_concept_feedback(self):
        _root, owner = self.make()
        sensory = owner.sensory
        before = torch.random.get_rng_state().clone()
        cases = {"vision": (1, 4, 2, 2), "image": (1, 2, 2, 2),
            "audio": (1, 2, 4), "video": (1, 2, 2, 2, 2)}
        for modality, shape in cases.items():
            latent = torch.zeros(shape); latent.reshape(-1)[0] = 1.
            left = sensory.spatial_embedding(modality, latent, torch.zeros((1, 4)))
            shifted = latent.roll(1, dims=2 if modality in ("audio", "video") else -1)
            right = sensory.spatial_embedding(modality, shifted, torch.zeros((1, 4)))
            self.assertFalse(torch.equal(left, right), modality)
            first = sensory.feedback(left, torch.tensor([[.4, -.2, .1, .3]]))
            second = sensory.feedback(left, torch.tensor([[-.1, .3, .5, -.2]]))
            self.assertFalse(torch.equal(first, second), modality)
            self.assertTrue(torch.isfinite(first).all())
            del left, right, first, second
        gc.collect()
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    @torch.no_grad()
    def test_actual_sensory_quota_and_source_swap_refuse_before_reading_native_heads(self):
        _root, owner = self.make()
        sensory, before = owner.sensory, dict(self.ledger.held)
        latent = torch.ones((1, 2, 2, 2))
        with patch.object(sensory.heads["image_spatial"], "forward", side_effect=AssertionError("unadmitted sensory head read")):
            self.ledger.fail = "retained same-brain sensory feedback"
            with self.assertRaisesRegex(RuntimeError, "retained same-brain sensory feedback"):
                sensory.spatial_embedding("image", latent, torch.zeros((1, 4)))
            self.ledger.fail = None
            def replace(_size, _purpose):
                self.ledger.on_reserve = None
                owner._modules["sensory"] = torch.nn.Module()
            self.ledger.on_reserve = replace
            try:
                with self.assertRaisesRegex(ValueError, "changed during resource admission"):
                    sensory.spatial_embedding("image", latent, torch.zeros((1, 4)))
            finally: owner._modules["sensory"] = sensory
        self.assertEqual(self.ledger.held, before)

    def test_same_brain_sensory_binding_cannot_be_copied_to_another_component(self):
        root, owner = self.make()
        foreign = object.__new__(Q.TinyImageImagination); torch.nn.Module.__init__(foreign)
        foreign.__dict__["_standard_sensory_feedback"] = root.modalities.image.__dict__["_standard_sensory_feedback"]
        with self.assertRaisesRegex(ValueError, "different original component"):
            Q.sensory_feedback_for(foreign)
        self.assertIs(Q.sensory_feedback_for(root.modalities.image), owner.sensory)

    def test_same_brain_perception_refuses_a_foreign_hub_before_reading_context_or_heads(self):
        root, owner = self.make()
        foreign, _other_owner = self.make()
        feedback = importlib.import_module(PACKAGE + ".native_sensory_feedback")
        original, held = root.modalities, dict(self.ledger.held)
        root.modalities = foreign.modalities
        try:
            with self.assertRaisesRegex(ValueError, "different original brains"):
                feedback.perceive_native(root, "image", torch.zeros((1, 3, 8, 8)))
            self.assertEqual(self.ledger.held, held)
            self.assertIs(root.decoder.standard_regional, owner)
        finally: root.modalities = original

    @torch.no_grad()
    def test_actual_hub_perception_uses_retained_brain_interpretation_to_focus_native_input(self):
        root = self.shell(descriptor())
        before_rng = torch.random.get_rng_state().clone()
        with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
            # Just one actual tiny codec, not a full hub, decoder or brain.
            root.modalities.image = Q.TinyImageImagination(4, 8, 2)
            owner = F.construct_standard_regional(root, generator=generator)
        self.pager.bind_names((("decoder.", root.decoder), ("modalities.", root.modalities)))
        root.config.vision_enabled, root.config.image_enabled = False, True
        root.liquid_state = torch.tensor([[.4, -.2, .1, .3]])
        feedback = importlib.import_module(PACKAGE + ".native_sensory_feedback")
        pixels = torch.linspace(-.9, .9, 3 * 8 * 8).reshape(1, 3, 8, 8)
        first = feedback.perceive_native(root, "image", pixels)
        root.liquid_state = torch.tensor([[-.1, .3, .5, -.2]])
        second = feedback.perceive_native(root, "image", pixels)
        self.assertFalse(torch.equal(first, second))
        latent = torch.tensor([[[[.1, .6], [.2, -.7]], [[.5, .9], [-.3, .4]]]])
        base = torch.zeros((1, 4))
        first_focus = owner.sensory.spatial_embedding("image", latent, base, concept=torch.tensor([[1., 0., 0., 0.]]))
        second_focus = owner.sensory.spatial_embedding("image", latent, base, concept=torch.tensor([[0., 1., 0., 0.]]))
        self.assertFalse(torch.equal(first_focus, second_focus))
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        del first, second, first_focus, second_focus
        gc.collect()

    @torch.no_grad()
    def test_all_four_actual_native_codecs_share_original_feedback_without_global_rng_mutation(self):
        feedback = importlib.import_module(PACKAGE + ".native_sensory_feedback")
        before_rng = torch.random.get_rng_state().clone()
        for kind, make, shape in (("vision", lambda: Q.TinyVisionEncoder(4, 2), (1, 3, 8, 8)),
                ("image", lambda: Q.TinyImageImagination(4, 8, 2), (1, 3, 8, 8)),
                ("audio", lambda: Q.TinyAudioCodec(4, 8, 2), (1, 1, 8)),
                ("video", lambda: Q.TinyVideoImagination(4, 8, 2, 2), (1, 3, 2, 8, 8))):
            root = self.shell(descriptor())
            with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
                setattr(root.modalities, kind, make())
                owner = F.construct_standard_regional(root, generator=generator)
            root.config.vision_enabled, root.config.image_enabled = kind == "vision", kind == "image"
            root.config.audio_enabled, root.config.video_enabled = kind == "audio", kind == "video"
            root.liquid_state = torch.tensor([[.4, -.2, .1, .3]])
            count = 1
            for length in shape: count *= length
            source = torch.linspace(-.8, .8, count).reshape(shape)
            output = feedback.perceive_native(root, "image" if kind == "vision" else kind, source,
                live_sequence=kind == "video")
            self.assertEqual(tuple(output.shape), (1, 4))
            self.assertTrue(torch.isfinite(output).all())
            self.assertIs(Q.sensory_feedback_for(getattr(root.modalities, kind)), owner.sensory)
            del output
            gc.collect()
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))

    @torch.no_grad()
    def test_shared_spatial_stream_visits_every_location_across_bounded_tiles(self):
        _root, owner = self.make()
        observed = []
        def record(_module, inputs): observed.append(inputs[0].detach().clone())
        hook = owner.sensory.heads["audio_spatial"].register_forward_pre_hook(record)
        try:
            latent = torch.arange(260, dtype=torch.float32).reshape(1, 2, 130) / 260.
            result = owner.sensory.spatial_embedding("audio", latent, torch.zeros((1, 4)),
                concept=torch.tensor([[.1, .2, -.3, .4]]))
        finally: hook.remove()
        self.assertEqual([part.shape[1] for part in observed], [64, 64, 2])
        actual = torch.cat(observed, dim=1)
        self.assertTrue(torch.equal(actual[..., :2], latent.transpose(1, 2)))
        self.assertTrue(torch.allclose(actual[0, :, -1], torch.linspace(-1., 1., 130)))
        self.assertTrue(torch.isfinite(result).all())
        del result
        gc.collect()

    @torch.no_grad()
    def test_detached_sensory_storage_keeps_actual_custody_until_last_alias_dies(self):
        root, owner = self.make()
        baseline = dict(self.ledger.held)
        result = owner.sensory.feedback(torch.tensor([[.1, .2, .3, .4]]), torch.tensor([[.4, -.1, .2, .3]]))
        alias = result.detach()[:, :2]
        del result
        gc.collect()
        self.assertGreater(len(self.ledger.held), len(baseline))
        with self.assertRaisesRegex(RuntimeError, "live derivative activity"):
            F.close_standard_regional(root)
        self.assertTrue(torch.isfinite(alias).all())
        del alias
        gc.collect()
        owner.sensory.retry_sensory_output_custody()
        self.assertEqual(self.ledger.held, baseline)

    def test_sensory_derivative_graph_and_storage_share_one_retained_promise(self):
        _root, owner = self.make()
        baseline = dict(self.ledger.held)
        source = torch.tensor([[.1, .2, .3, .4]], requires_grad=True)
        result = owner.sensory.feedback(source, torch.tensor([[.4, -.1, .2, .3]]))
        loss, alias = result.sum(), result.detach()
        del result, alias
        gc.collect()
        owner.sensory.retry_sensory_output_custody()
        self.assertGreater(len(self.ledger.held), len(baseline))
        del loss
        gc.collect()
        owner.sensory.retry_sensory_output_custody()
        self.assertEqual(self.ledger.held, baseline)

    @torch.no_grad()
    def test_sensory_loss_admits_before_prediction_and_decoder_removal_invalidates_binding(self):
        root, owner = self.make()
        sensory, baseline = owner.sensory, dict(self.ledger.held)
        value, concept = torch.ones((1, 4)), torch.full((1, 4), .2)
        with patch.object(sensory.heads["sensory_prediction"], "forward", side_effect=AssertionError("prediction read before admission")):
            self.ledger.fail = "retained same-brain sensory feedback"
            with self.assertRaisesRegex(RuntimeError, "retained same-brain sensory feedback"):
                sensory.sensory_loss(value, concept)
            self.ledger.fail = None
            def remove(_size, _purpose):
                self.ledger.on_reserve = None
                root.decoder._modules.pop("standard_regional")
            self.ledger.on_reserve = remove
            try:
                with self.assertRaisesRegex(ValueError, "original registered decoder"):
                    sensory.sensory_loss(value, concept)
                with self.assertRaisesRegex(ValueError, "original registered decoder"):
                    Q.sensory_feedback_for(root.modalities.image)
            finally: root.decoder._modules["standard_regional"] = owner
        self.assertEqual(self.ledger.held, baseline)

    def test_reentrant_admission_and_foreign_generator_cannot_publish_another_owner(self):
        root = self.shell(descriptor())
        rejected = []
        with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
            foreign = torch.Generator().manual_seed(19)
            before = generator.get_state().clone()
            with self.assertRaisesRegex(ValueError, "issued constructor"):
                F.construct_standard_regional(root, generator=foreign)
            self.assertTrue(torch.equal(before, generator.get_state()))
            def callback(_size, _purpose):
                self.ledger.on_reserve = None
                try: F.construct_standard_regional(root, generator=generator)
                except RuntimeError: rejected.append(True)
                else: self.fail("resource callback reentered actual birth publication")
                with self.assertRaisesRegex(RuntimeError, "reenter"):
                    with F.standard_native_initialization(root.config): pass
            self.ledger.on_reserve = callback
            owner = F.construct_standard_regional(root, generator=generator)
        self.assertEqual(rejected, [True])
        self.assertIs(root.decoder.standard_regional, owner)

    def test_callback_source_change_refuses_before_registration_and_rewinds_private_constructor_rng(self):
        root = self.shell(descriptor())
        original_policy = root.resource_policy
        with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
            before = generator.get_state().clone()
            def callback(_size, _purpose):
                self.ledger.on_reserve = None
                root.resource_policy = SimpleNamespace(reserve_ram=self.ledger.reserve)
            self.ledger.on_reserve = callback
            with self.assertRaisesRegex(ValueError, "changed during"):
                F.construct_standard_regional(root, generator=generator)
            self.assertEqual(root.decoder._modules, {})
            self.assertTrue(torch.equal(before, generator.get_state()))
            self.assertEqual(self.ledger.held, {})
            root.resource_policy = original_policy
            owner = F.construct_standard_regional(root, generator=generator)
            self.assertIs(root.decoder.standard_regional, owner)

    def test_failed_constructor_retirement_remains_owned_until_exact_close_retry(self):
        root = self.shell(descriptor())
        self.ledger.fail, self.ledger.release_fault = "constructor scratch", True
        with self.pager.construction(), F.standard_native_initialization(root.config) as generator:
            before = generator.get_state().clone()
            with self.assertRaises(F.StandardBirthCleanupError) as caught:
                F.construct_standard_regional(root, generator=generator)
            self.assertIs(caught.exception.retirement_owner, root)
            self.assertTrue(torch.equal(before, generator.get_state()))
            self.assertEqual(root.decoder._modules, {})
            self.assertTrue(root.__dict__["_standard_native_birth_retirements"])
            self.assertTrue(self.ledger.held)
        self.ledger.fail, self.ledger.release_fault = None, False
        F.close_standard_regional(root)
        self.assertEqual(self.ledger.held, {})
        self.assertNotIn("_standard_native_birth_retirements", root.__dict__)

    @torch.no_grad()
    def test_actual_worker_unload_and_reload_keep_identity_and_lease_until_frontier_retirement_succeeds(self):
        root, owner = self.make()
        frontier = owner.initial_state(1, device=torch.device("cpu"), dtype=torch.float32)
        root.close = lambda: F.close_standard_regional(root)
        source = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        worker = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        methods = [node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name in {"unload", "reload"}]
        calls, namespace = [], {"Any": Any, "Dict": Dict, "Optional": Optional,
            "AdaptiveBrain": SimpleNamespace(load=lambda *_args, **_kwargs: self.fail("reload crossed failed retirement")),
            "bind_trusted_backend_brain": lambda *_args: None}
        exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(source), "exec"), namespace)
        host = SimpleNamespace(brains={"brain": root}, _brain_id=lambda _params: "brain",
            _storage=lambda *_args: Path(self.temp.name), _owner_lease=lambda *_args: (object(), False),
            _discard_inline_generations=lambda _id: None, _clear_inline_staging=lambda _path: None,
            _release_owner_lease=lambda _id: calls.append("release"))
        # The extracted method keeps its actual production import; bind the
        # fixture's real package instead of importing a second engine copy.
        custody = importlib.import_module(PACKAGE + ".idle_output_custody")
        with patch.dict(sys.modules, {"omni_core": sys.modules[PACKAGE], "omni_core.idle_output_custody": custody}):
            try:
                for method in ("unload", "reload"):
                    with self.assertRaisesRegex(RuntimeError, "live private frontiers"):
                        namespace[method](host, {}, None)
                    self.assertIs(host.brains["brain"], root)
                    self.assertEqual(calls, [])
                    self.assertIsNotNone(frontier.activity)
            finally: frontier.close()
            self.assertEqual(namespace["unload"](host, {}, None), {"brainId": "brain", "unloaded": True})
        self.assertEqual(host.brains, {})
        self.assertEqual(calls, ["release"])


if __name__ == "__main__": unittest.main()
