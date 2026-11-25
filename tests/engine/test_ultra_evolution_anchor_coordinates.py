"""Actual geometry/graph component tests, not private candidate lifecycle.

Geometry metadata below is deliberately component-only. Public source/candidate
issuance remains fail-closed and needs separate genuine Complete custody proof.
"""
import copy
import gc
import hashlib
import importlib
from pathlib import Path
import struct
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_ultra_native_width_layout as fixture
from . import test_ultra_connected_width as connected

torch, P = fixture.torch, fixture.P
A = importlib.import_module(P + ".ultra_evolution_anchor_coordinates")
G = importlib.import_module(P + ".ultra_native_width")
J = importlib.import_module(P + ".ultra_geometry_journal")
T = importlib.import_module(P + ".ultra_native_geometry")
I = importlib.import_module(P + ".ultra_native_identity")
FILES = importlib.import_module(P + ".evolution_anchors")
CONSTRUCTION = importlib.import_module(P + ".ultra_native_construction")
IDENTITY = I.native_identity("anchor-component-original")


class AnchorGeometryCases(unittest.TestCase):
    setUp = fixture.NativeWidthLayoutTests.setUp
    cleanup = fixture.NativeWidthLayoutTests.cleanup
    build = fixture.NativeWidthLayoutTests.build
    source = fixture.NativeWidthLayoutTests.source
    parent = connected.ConnectedWidthCases.parent
    forest = connected.ConnectedWidthCases.forest
    apply = connected.ConnectedWidthCases.apply

    def backend(self, **options):
        value = fixture.fixture.B.UltraNativeConstruction(I.native_namespace(IDENTITY), seed=17,
            resources=self.ledger.hooks(), **options)
        self.backends.append(value); return value

    def single(self):
        backend = self.backend(metadata_budget_bytes=8 * 1024**2, auxiliary_budget_bytes=2 * 1024**2)
        with patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")), \
                patch.object(fixture.B.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain forbidden")):
            result = self.build(backend, lambda: self.source(backend))
        root, domain = result.module, result.registry_domain
        root.decoder.config.native_architecture = {"componentOnly": True}
        brain = SimpleNamespace(config=root.decoder.config, decoder=root.decoder, router=root.router)
        roots = tuple(root.children())
        def widen(width, heads):
            plan = fixture.W.plan_single_width(root, dict(d_model=width, idea_dim=width, d_ff=2 * width, n_heads=heads))
            with domain.quiescent_growth(): G._apply_owned_width(brain, ((domain, plan),), roots=roots, activity=False)
        return brain, domain, widen

    def test_actual_original_prefix_binds_stable_width_not_immutable_birth_width(self):
        brain, domain, widen = self.single()
        widen(4, 2)
        with domain.slow_transaction(): timeline = T.capture_geometry_timeline(brain)
        metadata = dict(config=copy.deepcopy(vars(brain.config)), nativeIdentity=IDENTITY, ultra_geometry_timeline=timeline)
        widen(6, 3)
        plan = A._coordinate_plan(metadata, domain, brain.config, scope="single")
        self.assertEqual((plan.original[0], plan.current[0], plan.segments), (4, 6, ((0, 0, 4),)))
        before = J.history_signature(domain._geometry_history)
        bad = copy.deepcopy(metadata)
        bad["ultra_geometry_timeline"]["events"][0]["record"]["planSha256"] = "f" * 64
        bad["ultra_geometry_timeline"]["sha256"] = J.digest({key: value for key, value in
            bad["ultra_geometry_timeline"].items() if key != "sha256"})
        with self.assertRaisesRegex(A.UltraAnchorCoordinateError, "ORIGINAL geometry journal prefix"):
            A._coordinate_plan(bad, domain, brain.config, scope="single")
        self.assertEqual(J.history_signature(domain._geometry_history), before)

    def test_actual_two_earlier_region_insertions_compose_old_anchor_coordinates_without_prefix_guess(self):
        forest, brain, _left, _right, roots, bindings = self.forest()
        brain.router = forest.root.router
        brain.config.native_architecture = {"componentOnly": True}
        metadata = dict(config=copy.deepcopy(vars(brain.config)), nativeIdentity=IDENTITY, ultra_connected={})
        for width, heads in ((4, 2), (6, 3)):
            plan = connected.X._plan_connected_components(brain, forest, ("left",),
                dict(d_model=width, idea_dim=width, d_ff=2 * width, n_heads=heads), bindings)
            self.apply(forest, brain, roots, plan)
        actual = A._coordinate_plan(metadata, forest.bridge_result.registry_domain, brain.config, scope="bridge")
        self.assertEqual((actual.original[0], actual.current[0]), (4, 8))
        self.assertEqual(actual.segments, ((0, 0, 2), (2, 6, 2)))
        bad = copy.deepcopy(metadata); bad["config"].update(d_model=5, idea_dim=5, d_ff=10)
        with self.assertRaisesRegex(ValueError, "frontier|provenance"):
            A._coordinate_plan(bad, forest.bridge_result.registry_domain, brain.config, scope="bridge")

    def test_public_issuer_does_not_accept_booleans_or_duck_typed_source_custody(self):
        for custody in (True, SimpleNamespace(validate=lambda: True)):
            with self.assertRaisesRegex(A.UltraAnchorCoordinateError, "issued private candidate"):
                A.issue_private_anchor_coordinates(custody, SimpleNamespace(), None,
                    expected_anchor_sha="a" * 64, expected_source_receipt={})


class AnchorBatchOwnershipCases(unittest.TestCase):
    def setUp(self):
        self.ledger = fixture.fixture.Ledger()
        self.plan = A.AnchorCoordinatePlan((4, 8, 2, 4), (6, 12, 2, 6), ((0, 0, 2), (2, 4, 2)), (), None)
        # Only the math/lifetime seam is under test here; no fake source is
        # submitted to the production issuer and no learning is claimed.
        self.mapper = SimpleNamespace(plan=self.plan, _require=lambda **kwargs: None)

    def batch(self):
        owner = A._BatchOwner(self.mapper, self.ledger.hooks().acquire(65536, "actual anchor graph component"), 65536)
        original = owner.retain(torch.tensor([[1., 2., 3., 4.]]))
        inputs = owner.retain(torch.tensor([[1., 2., 0., 0., 3., 4.]]))
        return A._AnchorBatch(self.mapper, owner, original, inputs), owner

    def test_retention_scores_only_exact_original_axes_and_keeps_backward_graphs_charged(self):
        batch, owner = self.batch()
        output = torch.tensor([[0., 0., 99., -99., 0., 0.]], requires_grad=True)
        loss = batch.loss(output)
        self.assertEqual(float(loss.detach()), 7.5)
        loss.backward()
        self.assertEqual(output.grad.tolist(), [[-.5, -1., 0., 0., -1.5, -2.]])
        alias = batch.inputs.detach()[:, :]
        batch.close(); del batch
        self.assertIsNotNone(owner.promise.lease)
        self.assertTrue(self.ledger.held)
        del output, loss; gc.collect(); owner.promise.retry_cleanup()
        self.assertIsNotNone(owner.promise.lease)  # Detached input view still owns native storage.
        del alias; gc.collect(); owner.promise.retry_cleanup()
        self.assertIsNone(owner.promise.lease)
        self.assertFalse(self.ledger.held)

    def test_original_anchor_mutation_refuses_instead_of_silently_changing_the_reference(self):
        batch, owner = self.batch()
        batch.original.numpy()[0, 0] = 88.  # Also catches NumPy edits that bypass Tensor._version.
        with self.assertRaisesRegex(A.UltraAnchorCoordinateError, "immutable original anchor row changed"):
            batch.loss(torch.zeros(1, 6))
        batch.close(); del batch; gc.collect(); owner.promise.retry_cleanup()
        self.assertFalse(self.ledger.held)


class AnchorFileBatchCases(unittest.TestCase):
    """Real safetensors/batch admissions only, not candidate/source issuance.

    The source/root capability seam is deliberately inert so these bounded
    file controls cannot be mistaken for a genuine private candidate proof.
    """
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-anchor-file-")
        self.addCleanup(self.temporary.cleanup)
        self.ledger = fixture.fixture.Ledger()
        path = Path(self.temporary.name).resolve() / "retention.safetensors"
        anchors = FILES.save_retention_anchors(path, (torch.tensor([1., 2., 3., 4.]),
            torch.tensor([5., 6., 7., 8.])), count=2, width=4, candidate_id="batch-component")
        mapper = object.__new__(A.UltraAnchorCoordinates)
        mapper.plan = A.AnchorCoordinatePlan((4, 8, 2, 4), (6, 12, 2, 6), ((0, 0, 2), (2, 4, 2)), (), None)
        mapper.anchors, mapper.resources = anchors, self.ledger.hooks()
        mapper._stamp = A._file(path)[0]
        mapper._require = lambda **_kwargs: None  # This test does not issue source/root custody.
        mapper._thread, mapper._busy, mapper._owners = threading.get_ident(), False, []
        mapper._lease = mapper.resources.acquire(1024, "test component metadata")
        self.mapper = mapper
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.probe = self.ledger.deny = None
        gc.collect(); self.mapper.close()
        self.assertFalse(self.ledger.held)

    def test_real_streamed_file_reads_only_selected_original_rows_and_keeps_scalar_storage_admitted(self):
        before = self.mapper.anchors.path.read_bytes()
        with self.mapper.batch(1, 1) as batch:
            self.assertEqual(batch.original.tolist(), [[5., 6., 7., 8.]])
            self.assertEqual(batch.inputs.tolist(), [[5., 6., 0., 0., 7., 8.]])
            loss = batch.loss(torch.zeros(1, 6))
            self.assertEqual(float(loss), 43.5)
        with self.assertRaises(A.UltraAnchorRetirementError) as held:
            self.mapper.close()
        self.assertIs(held.exception.retirement_owner, self.mapper)
        self.assertIsNotNone(self.mapper._lease)
        del loss; gc.collect(); self.mapper.close()
        self.assertEqual(self.mapper.anchors.path.read_bytes(), before)

    def test_real_batch_admission_refusal_does_not_read_or_rewrite_original_file(self):
        before = self.mapper.anchors.path.read_bytes()
        self.ledger.deny = "exact native retention batch"
        with self.assertRaisesRegex(RuntimeError, "fixture allocation refusal"):
            with self.mapper.batch(0, 1): self.fail("unadmitted batch was yielded")
        self.assertFalse(self.mapper._busy)
        self.assertEqual(self.mapper._owners, [])
        self.assertEqual(self.mapper.anchors.path.read_bytes(), before)

    def test_actual_file_mutation_in_first_admission_callback_is_rejected_before_payload_read(self):
        spec = self.mapper.anchors.reader.specs["retention_anchors"]
        changed = []
        def callback(purpose):
            if "exact native retention batch" in purpose:
                with self.mapper.anchors.path.open("r+b") as handle:
                    handle.seek(spec.offset); handle.write(struct.pack("<f", 99.))
                changed.append(True)
        self.ledger.probe = callback
        with self.assertRaisesRegex(A.UltraAnchorCoordinateError, "changed before its admitted read"):
            with self.mapper.batch(0, 1): self.fail("mutated source was yielded")
        self.ledger.probe = None
        self.assertTrue(changed)
        self.assertFalse(self.mapper._busy)


class AnchorNativeMetricCases(unittest.TestCase):
    setUp = AnchorFileBatchCases.setUp
    cleanup = AnchorFileBatchCases.cleanup

    def test_actual_native_projection_scores_all_original_axes_and_rows_without_changing_learned_contacts(self):
        # Only the coordinate metric/operator join is qualified here. The
        # issued candidate/source seam stays explicitly inert, not forged into
        # a positive private lifecycle proof.
        backend = CONSTRUCTION.UltraNativeConstruction("anchor:metric-component", seed=17,
            resources=self.ledger.hooks(), metadata_budget_bytes=2 * 1024**2, auxiliary_budget_bytes=131072)
        self.addCleanup(backend.close)
        result = backend.build(lambda: fixture.N.PackedAdaptiveBitLinear(6, 6, bias=False))
        self.addCleanup(result.close)
        projector, domain = result.module, result.registry_domain
        projector.eval()
        self.mapper._key = A._KEY
        self.mapper.brain = SimpleNamespace(idea_adapter=projector, decoder=SimpleNamespace(
            working_attention_pager=SimpleNamespace(device_tile_budget_bytes=65536 + (4 + 6) * 4 * 64)))
        self.mapper.validate = lambda: True  # File/source issuance is a different boundary.
        def held(**kwargs):
            if kwargs.get("held"):
                self.assertTrue(domain._execution_gate.owns("slow"))
        self.mapper._require = held
        before = tuple(owner.generation_signature() for owner in result.owners)
        values = torch.tensor([[1., 2., 0., 0., 3., 4.], [5., 6., 0., 0., 7., 8.]])
        original = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]])
        with domain.slow_transaction(), torch.no_grad():
            output = projector(values)
            expected = float(torch.nn.functional.mse_loss(output[:, [0, 1, 4, 5]], original))
            del output
            measured = A.measure_private_anchor_retention(self.mapper)
        self.assertAlmostEqual(measured, expected, places=5)
        self.assertEqual(tuple(owner.generation_signature() for owner in result.owners), before)
        self.mapper.close()

    def test_metric_refuses_unissued_mapper_and_insufficient_actual_compute_allowance(self):
        with self.assertRaisesRegex(A.UltraAnchorCoordinateError, "issued coordinate mapper"):
            A.measure_private_anchor_retention(self.mapper)
        self.mapper._key = A._KEY
        adapter = torch.nn.Identity().eval()
        self.mapper.brain = SimpleNamespace(idea_adapter=adapter, decoder=SimpleNamespace(
            working_attention_pager=SimpleNamespace(device_tile_budget_bytes=65536)))
        with torch.no_grad(), self.assertRaisesRegex(A.UltraAnchorCoordinateError, "actual compute allowance"):
            A.measure_private_anchor_retention(self.mapper)


if __name__ == "__main__": unittest.main()
