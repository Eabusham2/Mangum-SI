"""Actual tiny native method seams, not full candidate/model quality proof."""
import gc
import importlib
import hashlib
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from . import test_ultra_native_training as fixture

torch, B, N = fixture.torch, fixture.B, fixture.N
E = importlib.import_module(fixture.PACKAGE + ".ultra_native_evolution")
OLD = importlib.import_module(fixture.PACKAGE + ".evolution")
A = importlib.import_module(fixture.PACKAGE + ".ultra_evolution_anchor_coordinates")
FILES = importlib.import_module(fixture.PACKAGE + ".evolution_anchors")
JOURNAL = importlib.import_module(fixture.PACKAGE + ".ultra_geometry_journal")


class NativeEvolutionMethodTests(unittest.TestCase):
    setUp = fixture.UltraNativeTrainingTests.setUp
    cleanup = fixture.UltraNativeTrainingTests.cleanup
    host = fixture.UltraNativeTrainingTests.host
    source = fixture.UltraNativeTrainingTests.source
    brain = fixture.UltraNativeTrainingTests.brain

    def guarded_brain(self):
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")):
            brain = self.brain()
        brain.engine_path, brain.storage_path = self.directory / "engine", self.directory
        brain.config.native_architecture = {"sha256": "a" * 64}
        brain.config.idea_dim, brain.config.n_heads, brain.config.learning_rate = 1, 1, .001
        return brain

    def test_real_native_text_objective_keeps_every_original_window_and_private_rng(self):
        brain, seen = self.guarded_brain(), []
        ids = torch.tensor([[1, 2, 3, 4]])
        def windows(text, device, **kwargs):
            seen.append((text, device, kwargs)); return iter((ids,))
        brain.tokenizer = SimpleNamespace(pad_id=0, window_tensors=windows)
        original = brain.memory.vector_for_text
        brain.memory.vector_for_text = lambda text: torch.ones(16)
        before = torch.get_rng_state().clone()
        try:
            result = E._train(brain, ["actual method fixture"], None, 2, .0005, None, None)
        finally: brain.memory.vector_for_text = original
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["sourceWindows"], 2)
        self.assertEqual(result["epochs"], 2)
        self.assertTrue(result["allRequestedWindowsCompleted"])
        self.assertEqual(len(seen), 2)
        self.assertEqual(brain.counters["training_steps"], 2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertIsInstance(result["parameterChecksumAfter"], str)
        gc.collect()

    def test_actual_geometry_contains_each_projection_recurrence_and_cortical_owner_without_fresh_counts(self):
        brain = self.guarded_brain()
        geometry = E._geometry(brain)
        host = brain._ultra_native_host
        self.assertEqual(len(geometry["projections"]), len(host.result.owners))
        self.assertEqual(len(geometry["recurrences"]), 1)
        self.assertEqual(len(geometry["cortical"]), 1)
        self.assertEqual(geometry["recurrences"][0]["preNeurons"], 2)
        self.assertEqual(geometry["constructionArchitectureSha256"], "a" * 64)
        self.assertEqual(E._geometry(brain), geometry)
        self.assertTrue(all(value["paths"] for value in geometry["projections"]))

    def test_native_promote_and_rollback_never_use_old16_files(self):
        brain = self.guarded_brain()
        manager = OLD.NeuralEvolutionManager(brain)
        with patch.object(brain, "save", side_effect=AssertionError("no direct worker-side installation")), \
                patch.object(OLD, "_bundle_checksum", side_effect=AssertionError("legacy16 path forbidden")):
            with self.assertRaisesRegex(E.UltraNativeEvolutionIncomplete, "snapshot installation"):
                manager.promote("a" * 32)
            with self.assertRaisesRegex(E.UltraNativeEvolutionIncomplete, "snapshot recovery"):
                manager.rollback("a" * 32)
        self.assertFalse((self.directory / "ultra-evolution").exists())

    def test_ordinary_missing_candidate_stays_on_original_evaluator(self):
        ordinary = SimpleNamespace(engine_path=self.directory / "ordinary", device=torch.device("cpu"))
        manager = OLD.NeuralEvolutionManager(ordinary)
        with patch.object(E, "evaluate", side_effect=AssertionError("ordinary architecture dispatched to Ultra")):
            with self.assertRaisesRegex(ValueError, "does not exist"): manager.evaluate("a" * 32)

    def test_optional_coordinate_metric_join_preserves_existing_default_order_and_actual_native_modes(self):
        brain, calls = self.guarded_brain(), []
        modes = tuple((module, module.training) for module in brain._ultra_native_host.result.module.modules())
        def metric(name, value):
            def measured(*_args):
                calls.append(name)
                self.assertTrue(all(not module.training for module, _mode in modes))
                return value
            return measured
        manager = SimpleNamespace(_objective_loss=metric("objective", 2.), _capability_loss=metric("capability", 3.),
            _latent_loss=metric("retention", 4.))
        result = E._metrics(manager, brain, ["selected literal source"], None)
        self.assertEqual(calls, ["objective", "capability", "retention"])
        self.assertEqual(result, {"objectiveLoss": 2., "capabilityLoss": 3., "retentionLoss": 4.})
        self.assertEqual(tuple((module, module.training) for module, _mode in modes), modes)
        with patch.object(brain, "parameter_checksum", side_effect=AssertionError("foreign coordinates reached learned source")):
            with self.assertRaisesRegex(ValueError, "another private anchor/candidate lifetime"):
                E._metrics(manager, brain, (), None, coordinates=SimpleNamespace(brain=brain))

    def test_non_ultra_region_path_is_refused_before_holdouts_or_parent_save(self):
        ordinary = SimpleNamespace(engine_path=self.directory / "ordinary-region-target", device=torch.device("cpu"),
            save=lambda: self.fail("ordinary source must not save for a qualified Ultra path"))
        manager = OLD.NeuralEvolutionManager(ordinary)
        with patch.object(OLD, "load_registered_geometry_holdouts", side_effect=AssertionError("no holdout/source effects")):
            with self.assertRaisesRegex(ValueError, "actual connected Ultra private candidate"):
                manager.propose(architecture_change={"mutation": "resize-width", "dModel": 4, "regionPath": ["left"]})
        self.assertFalse(ordinary.engine_path.exists())

    def test_private_width_authoring_rejects_unissued_custody_without_reading_caller_flags(self):
        WIDTH = importlib.import_module(fixture.PACKAGE + ".ultra_native_width")
        for value in (True, SimpleNamespace(brain=SimpleNamespace(), begin_mutation=lambda: self.fail("unissued mutation"))):
            with self.assertRaisesRegex(WIDTH.UltraNativeWidthError, "issued private Complete candidate custody"):
                WIDTH.grow_private_width(value, {"mutation": "resize-width", "dModel": 4})


class ProtectedOriginalEvaluationRoutingCases(unittest.TestCase):
    """Pure boundary spies; no checkpoint/source/restore authority is issued."""
    def receipt(self, marker):
        CHECKPOINT = importlib.import_module(fixture.PACKAGE + ".ultra_evolution_checkpoint")
        STORE = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")
        brain_id = "inert-evaluation-routing"
        pointer = STORE.StatePointer("brain-ultra-complete:" + hashlib.sha256(brain_id.encode()).hexdigest(),
            "gen-" + marker * 32, 1, marker * 64).record()
        value = {"format": CHECKPOINT.FORMAT, "version": CHECKPOINT.VERSION, "brainId": brain_id,
            "metadataSha256": marker * 64, "filesSha256": marker * 64, "fileCount": 0,
            "physicalCheckpointBytes": 0, "holdoutBenchmarkSha256": None,
            "completeParent": {"format": "omni-ultra-complete-brain-state", "version": 1,
                "pointer": pointer, "metadataSha256": marker * 64}}
        value["sha256"] = E._digest(value)
        return CHECKPOINT.validate_checkpoint_receipt(value)

    def inputs(self, mutation):
        candidate_id, expected = "a" * 32, self.receipt("1")
        baseline = {"nativeFormat": "ultra26", "candidateId": candidate_id,
            "parentStateChecksum": "2" * 64, "parentCheckpoint": expected,
            "architecture": {"headGeometry": {"idea_dim": 4}}, "architectureMutation": mutation,
            "anchorTensorSha256": "3" * 64}
        record = {"status": "ready", "baselineManifestSha256": "4" * 64,
            "benchmarkSha256": OLD._json_sha256(OLD._benchmark_payload(baseline)), "parentCheckpoint": expected}
        paths = {name: Path("inert-no-file-access") / name for name in ("stable", "model", "evaluation")}
        manager = SimpleNamespace(brain=SimpleNamespace(resource_policy=object()),
            _baseline_paths=lambda _candidate_id: (Path("inert-manifest"), Path("inert-anchors")))
        return candidate_id, manager, baseline, record, paths

    def run_inert(self, values, opener):
        candidate_id, manager, baseline, record, paths = values
        with patch.object(E, "_load_record", return_value=(Path("inert-record"), record, paths)), \
                patch.object(E, "_read_json", return_value=baseline), \
                patch.object(OLD, "_file_sha256", return_value=baseline["anchorTensorSha256"]), \
                patch.object(E, "RetentionAnchorFile", return_value=object()), \
                patch.object(E.UltraEvolutionCheckpointSource, "open", side_effect=opener), \
                patch.object(E.UltraEvolutionPrivateStage, "restore", side_effect=AssertionError("no actual restore in pure route test")), \
                patch.object(E, "_record", return_value={}), \
                patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("no brain constructor")), \
                patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("no decoder constructor")):
            return E.evaluate(manager, candidate_id)

    def test_width_evaluation_refuses_different_protected_original_receipt_before_any_source_open(self):
        values = self.inputs({"mutation": "resize-width", "dModel": 6})
        values[2]["parentCheckpoint"] = self.receipt("5")
        with self.assertRaisesRegex(ValueError, "protected ORIGINAL checkpoint receipt"):
            self.run_inert(values, lambda *_args, **_kwargs: self.fail("source opened before original receipt comparison"))

    def test_width_evaluation_opens_protected_original_before_candidate_and_closes_it_on_failure(self):
        values, opened, closed = self.inputs({"mutation": "repartition-heads", "nHeads": 2}), [], []
        def opener(path, _region_id, **_kwargs):
            opened.append(path)
            if len(opened) == 1:
                self.assertEqual(path, values[4]["stable"] / "engine")
                return SimpleNamespace(receipt=lambda: values[3]["parentCheckpoint"], close=lambda: closed.append("original"))
            self.assertEqual(path, values[4]["model"] / "engine")
            raise RuntimeError("stop at candidate source boundary")
        with self.assertRaisesRegex(RuntimeError, "candidate source boundary"):
            self.run_inert(values, opener)
        self.assertEqual(opened, [values[4]["stable"] / "engine", values[4]["model"] / "engine"])
        self.assertEqual(closed, ["original"])

    def test_non_width_evaluation_keeps_its_existing_model_source_first_route(self):
        values, opened = self.inputs({"mutation": "grow-depth", "addLayers": 1}), []
        def opener(path, _region_id, **_kwargs):
            opened.append(path)
            raise RuntimeError("stop at existing model source boundary")
        with self.assertRaisesRegex(RuntimeError, "existing model source boundary"):
            self.run_inert(values, opener)
        self.assertEqual(opened, [values[4]["model"] / "engine"])


class MappedReplayNativeMethodCases(unittest.TestCase):
    """Actual all-six learner/batch custody, not private-source issuance.

    The immutable checkpoint seam is explicitly inert; genuine native host,
    RCC, learned owners, writer receipts, private RNG and file reads are used.
    No full Brain/decoder initializer or user training source is involved.
    """
    setUp = fixture.UltraNativeTrainingTests.setUp
    cleanup = fixture.UltraNativeTrainingTests.cleanup
    host = fixture.UltraNativeTrainingTests.host
    brain = fixture.UltraNativeTrainingTests.brain

    def source(self, host):
        root, width = torch.nn.Module(), 2
        decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(seed=41, hardware_tier="ultra-workstation", d_model=width, idea_dim=width,
            d_ff=2 * width, n_heads=1, n_layers=0, vocab_size=5, max_seq_len=12, gradient_checkpointing=False,
            grad_clip=1., metaplasticity=False, slow_stability_strength=.025, best_work_enabled=False,
            consolidation_enabled=True, learning_rate=.001)
        decoder.native_core_pager = None
        decoder.embedding = N.PackedAdaptiveTernaryEmbedding(5, width)
        decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
        decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12, digits=2), N.PackedAdaptiveTernaryScalar(.15)
        decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
        decoder.final_norm, decoder.language_head = N.RMSNorm(width), N.PackedAdaptiveBitLinear(width, 5)
        decoder.action_policy = N.PackedAdaptiveBitLinear(width, 3)
        decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
        decoder._ultra_cortical_region = host.backend.construct_cortical_region(width)
        root.decoder, root.memory_bridge = decoder, N.PackedAdaptiveBitLinear(16, width)
        root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(width, 2 * width), torch.nn.SiLU(),
            N.PackedAdaptiveBitLinear(2 * width, width))
        root.router, root.liquid = fixture.S.AssociativeSpikingRouter(width, 2), fixture.Liquid.LiquidController(width)
        root.modalities = torch.nn.Sequential(N.PackedAdaptiveBitLinear(width, width))
        root.memory = fixture.NC.construct_native_substrate(fixture.V.NeuralSubstrate, (16,), {"seed": 41})
        return root

    def component(self):
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")):
            brain = self.brain()
        brain.liquid_state = torch.zeros(1, 2)
        brain.decoder.working_attention_pager = SimpleNamespace(device_tile_budget_bytes=65536 + 4 * 4 * 64)
        brain._organic_state = lambda: {"predictionError": 0., "uncertainty": 0., "novelty": 0., "tension": 0.}
        host = brain._ultra_native_host
        domain = host.result.registry_domain
        path = self.directory / ("anchor-" + str(len(self.hosts)) + ".safetensors")
        anchors = FILES.save_retention_anchors(path, (torch.tensor([.2, .8]), torch.tensor([.4, .6])),
            count=2, width=2, candidate_id="mapped-logical-component")
        mapper = object.__new__(A.UltraAnchorCoordinates)
        mapper._key, mapper.brain, mapper.host, mapper.domain = A._KEY, brain, host, domain
        mapper.boundary, mapper.scope, mapper.resources = domain, "single", host.resources.hooks()
        mapper.anchors, mapper.expected_sha = anchors, hashlib.sha256(path.read_bytes()).hexdigest()
        mapper.plan = A.AnchorCoordinatePlan((2, 4, 1, 2), (2, 4, 1, 2), ((0, 0, 2),),
            JOURNAL.history_signature(domain._geometry_history), None)
        mapper._stamp, mapper._anchors = A._file(path)[0], A._anchor_signature(anchors)
        mapper.source = SimpleNamespace(source=SimpleNamespace(metadata_sha256="component-only-inert-source"),
            require=lambda: None, validate=lambda: True)
        mapper._source_sha = mapper.source.source.metadata_sha256
        mapper._thread, mapper._owners, mapper._busy = threading.get_ident(), [], False
        mapper._lease = mapper.resources.acquire(1024, "actual component anchor metadata")
        self.addCleanup(mapper.close)
        return brain, mapper

    def test_actual_mapped_replay_joins_same_all_six_native_learning_and_owned_rng_without_process_rng_changes(self):
        brain, mapper = self.component()
        domain = brain._ultra_native_host.result.registry_domain
        process, private = torch.get_rng_state().clone(), domain.generator.get_state().clone()
        before = mapper.anchors.path.read_bytes()
        measured = E._train(brain, (), mapper.anchors, 1, None, None, None, coordinates=mapper)
        self.assertEqual(measured["steps"], 2)
        self.assertEqual(measured["sourceWindows"], 2)
        self.assertEqual(measured["replayExamples"], 2)
        self.assertEqual(brain.counters["training_steps"], 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), process))
        self.assertFalse(torch.equal(domain.generator.get_state(), private))
        self.assertEqual(mapper.anchors.path.read_bytes(), before)
        self.assertIsNone(domain.execution_status()["exclusiveKind"])
        mapper.close()

    def test_plain_learning_writer_and_another_real_all_six_scope_cannot_authorize_anchor_reads(self):
        brain, mapper = self.component()
        domain = brain._ultra_native_host.result.registry_domain
        with domain.execution_write(kind="learning"), self.assertRaisesRegex(RuntimeError, "actual complete all-model learning scope"):
            mapper._require(held=True)
        other, other_mapper = self.component()
        with fixture.T.native_training_batch(other), self.assertRaisesRegex(A.UltraAnchorCoordinateError, "exact all-six native source closure"):
            mapper._require(held=True)
        mapper.close(); other_mapper.close()


if __name__ == "__main__": unittest.main()
