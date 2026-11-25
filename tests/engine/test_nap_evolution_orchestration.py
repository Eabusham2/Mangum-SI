"""Constructor-free Nap routing and sealed-evaluation seams, not model quality."""
import ast
from contextlib import ExitStack, nullcontext
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from omni_core import evolution as E
from omni_core import ultra_native_evolution as U
from omni_core.persistence import atomic_write_json
from tests.engine import test_native_evolution_statistics as statistics_fixtures


def nap_stub(events=None):
    events = events if events is not None else []
    module = ModuleType("omni_core.nap")
    module.validate_request = Mock()
    module.prepare_nap = Mock(side_effect=lambda *_args, **_kw: events.append("prepare") or {
        "texts": (" literal material ",), "development": {"developmentSha256": "d" * 64},
        "holdoutBenchmarkSha256": "f" * 64, "leases": [object()]})
    module.close_prepared_nap = Mock(side_effect=lambda _value: events.append("close"))
    recipe = SimpleNamespace(validate=lambda: SimpleNamespace(evidence=lambda: {"method": "google-sleep-v2"}))
    module.NapRecipe = lambda: recipe
    return module


class NapProposalBoundaryTests(unittest.TestCase):
    def manager(self):
        manager = E.NeuralEvolutionManager.__new__(E.NeuralEvolutionManager)
        manager.brain, manager.engine_path = object(), Path("inert-engine")
        manager._propose_impl = Mock(return_value={"same": "legacy-result"})
        return manager

    def test_unused_route_never_imports_nap_or_touches_preflight(self):
        manager = self.manager()
        with patch.dict(sys.modules, {"omni_core.nap": None}), \
                patch.object(E, "assert_architecture_quiescent", side_effect=AssertionError("Nap-only preflight")):
            self.assertEqual(manager.propose(texts=["ordinary"], epochs=2), {"same": "legacy-result"})
        self.assertNotIn("nap_prepared", manager._propose_impl.call_args.kwargs)
        self.assertEqual(manager._propose_impl.call_args.kwargs["texts"], ["ordinary"])

    def test_invalid_flag_or_development_without_nap_fails_before_any_work(self):
        for options in ({"nap": 1}, {"nap": "yes"}, {"nap": None}, {"nap_development": []}):
            with self.subTest(options=options):
                manager = self.manager()
                with self.assertRaises(ValueError): manager.propose(**options)
                manager._propose_impl.assert_not_called()

    def test_preflight_happens_before_candidate_and_releases_sources_afterward(self):
        events, manager = [], self.manager()
        module = nap_stub(events)
        literal, declarations = [" original \0 literal "], {"token": ["explicit"]}
        def invoke(**kwargs):
            events.append("candidate")
            self.assertIs(kwargs["texts"], literal)
            self.assertIsNone(kwargs["geometry_holdouts"])
            self.assertEqual(kwargs["nap_prepared"]["napRecipe"], {"method": "google-sleep-v2"})
            return {"status": "rejected", "reason": "inert fixture"}
        manager._propose_impl.side_effect = invoke
        with patch.dict(sys.modules, {"omni_core.nap": module}), \
                patch.object(E, "assert_architecture_quiescent", side_effect=lambda *_: events.append("quiescent")), \
                patch.object(E, "register_geometry_holdouts", side_effect=lambda *_a, **_k: events.append("register-final")), \
                patch.object(E, "load_registered_geometry_holdouts", side_effect=lambda *_a, **_k: events.append("load-final")):
            manager.propose(nap=True, texts=literal, geometry_holdouts=declarations, nap_development=[{"path": "dev", "records": 2}])
        self.assertEqual(events, ["quiescent", "register-final", "load-final", "prepare", "candidate", "close"])
        self.assertIs(module.prepare_nap.call_args.kwargs["texts"], literal)
        module.close_prepared_nap.assert_called_once()

    def test_missing_final_data_never_prepares_or_mutates_a_candidate(self):
        manager, module = self.manager(), nap_stub()
        with patch.dict(sys.modules, {"omni_core.nap": module}), \
                patch.object(E, "assert_architecture_quiescent"), \
                patch.object(E, "load_registered_geometry_holdouts", side_effect=ValueError("missing final checks")):
            with self.assertRaisesRegex(ValueError, "missing final"): manager.propose(nap=True)
        module.prepare_nap.assert_not_called()
        manager._propose_impl.assert_not_called()

    def test_cancelled_candidate_releases_actual_prepared_owner(self):
        manager, module = self.manager(), nap_stub()
        manager._propose_impl.side_effect = InterruptedError("stop")
        with patch.dict(sys.modules, {"omni_core.nap": module}), \
                patch.object(E, "assert_architecture_quiescent"), patch.object(E, "load_registered_geometry_holdouts"):
            with self.assertRaises(InterruptedError): manager.propose(nap=True)
        module.close_prepared_nap.assert_called_once_with(manager._propose_impl.call_args.kwargs["nap_prepared"])

    def test_benchmark_additions_are_only_present_for_nap(self):
        baseline = {"parentStateChecksum": "a", "anchorTensorSha256": "b", "architecture": {"unchanged": True}}
        original = E._benchmark_payload(baseline)
        self.assertEqual(set(original), {"evaluator", "capabilityProbes", "parentStateChecksum", "anchorTensorSha256",
            "architecture", "architectureMutation"})
        enhanced = E._benchmark_payload({**baseline, "napBefore": {"actual": 1}, "napRecipe": {"method": "google-sleep-v2"},
            "napDevelopmentSha256": "d", "napHoldoutBenchmarkSha256": "h"})
        self.assertNotEqual(E._json_sha256(enhanced), E._json_sha256(original))
        self.assertEqual({key: enhanced[key] for key in original}, original)


class NapProofCustodyTests(unittest.TestCase):
    def test_identity_cannot_be_stripped_or_relabelled_as_ordinary_training(self):
        training = {"nap": {"completed": True}}
        record = {"napRequested": True, "nap": training["nap"], "training": training}
        baseline = {"napBefore": {"sealed": True}}
        self.assertTrue(E._nap_candidate(record, baseline))
        self.assertFalse(E._nap_candidate({}, {}))
        for forged in ({}, {**record, "napRequested": False}, {**record, "nap": {"completed": False}}):
            with self.subTest(forged=forged), self.assertRaises(ValueError): E._nap_candidate(forged, baseline)

    def test_completed_proof_and_losses_are_bound_to_exact_evaluated_saved_files(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = E.NeuralEvolutionManager.__new__(E.NeuralEvolutionManager)
            manager.brain, manager.baselines_path = SimpleNamespace(), Path(directory)
            helper = ModuleType("omni_core.nap_evolution_proof")
            helper.seal_nap_training = Mock(return_value={"exactProof": "native component tested separately"})
            helper.verify_nap_training = Mock(return_value=True)
            helper.verify_nap_proof_bindings = Mock(return_value=True)
            baseline = {"napBefore": {"actualGeometry": 1}, "benchmarkSha256": "b" * 64}
            training = {"nap": {"completed": True, "method": "google-sleep-v2"}}
            candidate = object()
            with patch.dict(sys.modules, {"omni_core.nap_evolution_proof": helper}):
                proof_sha = manager._seal_nap_training("candidate", candidate, {"newOwners": 3}, training, baseline,
                    state_checksum="s" * 64, metadata_sha256="m" * 64,
                    metrics={"objectiveLoss": .8, "capabilityLoss": 1., "retentionLoss": 1.})
                record = {"napRequested": True, "nap": training["nap"], "training": training, "napTrainingProofSha256": proof_sha}
                value = manager._load_nap_training("candidate", record, baseline, state_checksum="s" * 64,
                    metadata_sha256="m" * 64, candidate=candidate, signature={"newOwners": 3})
                self.assertEqual(value["candidateObjectiveLoss"], .8)
                helper.verify_nap_training.assert_called_once()
                helper.verify_nap_proof_bindings.assert_not_called()
                evaluation = {"napTrainingProofSha256": proof_sha, "checks": {"napCompleted": True}}
                manager._load_nap_training("candidate", record, baseline, state_checksum="s" * 64,
                    metadata_sha256="m" * 64, evaluation=evaluation)
                self.assertEqual(helper.verify_nap_proof_bindings.call_args.kwargs,
                    {"candidate_id": "candidate", "state_checksum": "s" * 64, "metadata_sha256": "m" * 64})
                for changed in ({**evaluation, "napTrainingProofSha256": "changed"}, {**evaluation, "checks": {}}):
                    with self.assertRaisesRegex(ValueError, "exact independently evaluated"):
                        manager._load_nap_training("candidate", record, baseline, state_checksum="s" * 64,
                            metadata_sha256="m" * 64, evaluation=changed)
                value["candidateObjectiveLoss"] = 0.
                atomic_write_json(Path(directory) / "candidate.nap.json", value)
                with self.assertRaisesRegex(ValueError, "independently recorded"):
                    manager._load_nap_training("candidate", record, baseline, state_checksum="s" * 64, metadata_sha256="m" * 64)


class NapEvaluationGates(unittest.TestCase):
    def test_nap_uses_protected_objective_and_zero_regression_not_legacy_tolerance(self):
        fixture = statistics_fixtures.NativeStatisticsGates()
        for capability, retention, expected in ((1., 1., True), (1.000001, 1., False), (1., 1.000001, False)):
            with self.subTest(capability=capability, retention=retention), tempfile.TemporaryDirectory() as directory:
                manager, candidate, identity, _location, record, baseline = fixture.fixture(directory)
                baseline.update(napBefore={"proof": True}, parentParameterChecksum="a" * 64)
                training = {"nap": {"completed": True}}
                record.update(napRequested=True, nap=training["nap"], training=training,
                    napTrainingProofSha256="f" * 64, candidateParameterChecksum="d" * 64)
                # Forged, stale preliminary candidate metrics are not the Nap measurement.
                record["preliminaryMetrics"]["candidateObjectiveLoss"] = 99.
                manager._capability_loss = lambda *_: capability
                manager._latent_loss = lambda *_: retention
                manager._load_nap_training = Mock(return_value={"candidateObjectiveLoss": .8})
                result = fixture.evaluate_stub(manager, candidate, identity)
                self.assertEqual(result["passed"], expected)
                self.assertEqual(result["metrics"]["candidateObjectiveLoss"], .8)
                self.assertTrue(result["checks"]["napCompleted"])
                self.assertEqual(result["napTrainingProofSha256"], "f" * 64)
                self.assertIs(manager._load_nap_training.call_args.kwargs["candidate"], candidate)

    def test_missing_or_invalid_proof_cannot_become_evaluated(self):
        fixture = statistics_fixtures.NativeStatisticsGates()
        with tempfile.TemporaryDirectory() as directory:
            manager, candidate, identity, _location, record, baseline = fixture.fixture(directory)
            baseline["napBefore"] = {"sealed": True}
            training = {"nap": {"completed": True}}
            record.update(napRequested=True, nap=training["nap"], training=training)
            manager._load_nap_training = Mock(side_effect=ValueError("proof mismatch"))
            with self.assertRaisesRegex(ValueError, "proof mismatch"):
                fixture.evaluate_stub(manager, candidate, identity)
            self.assertEqual(record["status"], "rejected")

    def test_standard_promotion_verifies_nap_before_any_published_checkpoint_write(self):
        fixture = statistics_fixtures.NativeStatisticsGates()
        with tempfile.TemporaryDirectory() as directory:
            manager, _candidate, identity, _location, record, baseline = fixture.fixture(directory)
            training = {"nap": {"completed": True}}
            baseline["napBefore"] = {"sealed": True}
            evaluation = {"passed": True, "architecture": {"expertCount": 0}, "checks": {"napCompleted": True}}
            record.update(status="evaluated", evaluation=evaluation, napRequested=True, nap=training["nap"], training=training,
                parentParameterChecksum="p" * 64, parentStateChecksum="a" * 64)
            manager.brain.parameter_checksum = lambda: "p" * 64
            manager._verify_native_promotion_evidence = Mock(return_value=evaluation)
            manager._load_nap_training = Mock(side_effect=ValueError("missing exact Nap proof"))
            with patch.object(E, "assert_architecture_quiescent"), \
                    patch.object(E, "_bundle_checksum", side_effect=["a" * 64, "b" * 64]), \
                    patch.object(E, "_architecture_signature", return_value=evaluation["architecture"]), \
                    patch("omni_core.unlearning_fence.require_snapshot_source_fence"), \
                    patch.object(E, "_copy_atomic", side_effect=AssertionError("unverified candidate was published")):
                with self.assertRaisesRegex(ValueError, "missing exact Nap proof"): manager.promote(identity)
            self.assertIs(manager._load_nap_training.call_args.kwargs["evaluation"], evaluation)
            self.assertEqual(record["status"], "evaluated")


class UltraNapRoutingTests(unittest.TestCase):
    def run_proposal(self, root, *, complete):
        root = root.resolve()
        events, record = [], {}
        manager = SimpleNamespace(candidates_path=root / "candidates", baselines_path=root / "baselines",
            engine_path=root / "live" / "engine")
        manager.brain = SimpleNamespace(brain_id="routing-only", storage_path=root,
            resource_policy=object(), training_sources=[], save=lambda: events.append("save-parent"),
            parameter_checksum=lambda: "p" * 64, events=SimpleNamespace(append=Mock()))
        paths = {name: root / "native" / name for name in ("stable", "working", "model", "evaluation")}
        manager._baseline_paths = lambda _identity: (root / "manifest.json", root / "anchors.bin")
        manager._latent_anchors = lambda *_: SimpleNamespace(shape=(2, 3))
        parameter = ["p" * 64]
        candidate = SimpleNamespace(config=SimpleNamespace(idea_dim=3), save=lambda: events.append("save-candidate"),
            parameter_checksum=lambda: parameter[0])
        receipt = {"metadataSha256": "m" * 64, "physicalCheckpointBytes": 0}
        source = SimpleNamespace(receipt=lambda: receipt, validate=lambda: None, close=lambda: None, engine=paths["stable"] / "engine")
        custody = SimpleNamespace(brain=candidate, snapshot_current=lambda *_: source, validate=lambda: None, close=lambda: None)
        manager._seal_nap_training = Mock(side_effect=lambda *_a, **_k: events.append("seal") or "f" * 64)
        module = nap_stub()
        training = {"promoted": complete, "allRequestedWindowsCompleted": complete, "steps": int(complete),
            "nap": {"method": "google-sleep-v2", "completed": complete, "sameBrain": True,
                "finalHoldoutsUntouched": True, **({} if complete else {"reason": "No eligible contexts"})}}
        def run(actual_candidate, _directory, prepared, **_options):
            self.assertIs(actual_candidate, candidate)
            self.assertIs(prepared, options["nap_prepared"])
            events.append("nap")
            if complete: parameter[0] = "c" * 64
            return training
        module.run_nap = Mock(side_effect=run)
        proof = ModuleType("omni_core.nap_evolution_proof")
        proof.capture_nap_baseline = Mock(return_value={"actualBefore": True})
        options = {"nap_prepared": {"texts": (" literal ",) if complete else (), "napRecipe": {"method": "google-sleep-v2"},
            "development": {"developmentSha256": "d" * 64}, "holdoutBenchmarkSha256": "h" * 64}}
        def update(_manager, _directory, **values): record.update(values); return dict(record)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"omni_core.nap": module, "omni_core.nap_evolution_proof": proof}))
            for name, replacement in {
                "_require_native": lambda *_: None, "assert_architecture_quiescent": lambda *_: None,
                "load_registered_geometry_holdouts": lambda *_a, **_k: {},
                "native_evolution_frontier": lambda _brain: {"sha256": parameter[0]},
                "_paths": lambda *_: (root / "native", paths), "_record": update,
                "_read_only_measurement": lambda *_: nullcontext(), "_metrics": lambda *_a, **_k:
                    {"objectiveLoss": 1., "capabilityLoss": 1., "retentionLoss": 1.},
                "_geometry": lambda *_: {"originalGeometry": True}, "_insert": lambda *_: None,
                "_write_json": lambda *_: None, "_train": Mock(side_effect=AssertionError("legacy training forbidden for Nap")),
            }.items(): stack.enter_context(patch.object(U, name, replacement))
            stack.enter_context(patch.object(U.UltraEvolutionCheckpointSource, "stage", return_value=source))
            stack.enter_context(patch.object(U.UltraEvolutionPrivateStage, "restore", return_value=custody))
            stack.enter_context(patch.object(E, "_file_sha256", return_value="h" * 64))
            stack.enter_context(patch.object(E, "_geometry_holdout_metrics", return_value={"benchmarkSha256": "h" * 64}))
            result = U.propose(manager, **options)
        return result, events, manager, module

    def test_actual_explicit_branch_uses_private_candidate_and_seals_before_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            result, events, manager, module = self.run_proposal(Path(directory), complete=True)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["candidateType"], "neural")
        self.assertTrue(result["napRequested"])
        self.assertTrue(result["nap"]["completed"])
        self.assertEqual(result["napTrainingProofSha256"], "f" * 64)
        self.assertEqual(events, ["save-parent", "nap", "save-candidate", "seal"])
        manager._seal_nap_training.assert_called_once()
        module.run_nap.assert_called_once()

    def test_noop_cannot_produce_a_ready_candidate_or_completion_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            result, events, manager, _module = self.run_proposal(Path(directory), complete=False)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "No eligible contexts")
        self.assertFalse(result["nap"]["completed"])
        self.assertNotIn("napTrainingProofSha256", result)
        manager._seal_nap_training.assert_not_called()

    def test_ultra_runtime_selection_cannot_skip_exact_nap_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            training = {"nap": {"completed": True}}
            baseline = {"napBefore": {"sealed": True}, "parentStateChecksum": "p" * 64,
                "anchorTensorSha256": "a" * 64, "architecture": {"native": True}}
            receipt = {"metadataSha256": "c" * 64, "completeParent": {"fixture": True}}
            record = {"status": "evaluated", "napRequested": True, "nap": training["nap"], "training": training,
                "parentStateChecksum": "p" * 64, "candidateStateChecksum": "c" * 64,
                "parentParameterChecksum": "p" * 64, "candidateParameterChecksum": "c" * 64,
                "parentMetadataSha256": "p" * 64, "candidateCheckpoint": receipt,
                "baselineManifestSha256": "b" * 64}
            evaluation = {"benchmarkSha256": E._json_sha256(E._benchmark_payload(baseline))}
            manager = SimpleNamespace(engine_path=root / "live" / "engine",
                brain=SimpleNamespace(brain_id="inert", resource_policy=object(), parameter_checksum=lambda: "p" * 64),
                _load_native_evaluation=Mock(return_value=evaluation),
                _baseline_paths=lambda *_: (root / "baseline.json", root / "anchors"),
                _load_nap_training=Mock(side_effect=ValueError("exact proof required before selection")))
            source = SimpleNamespace(receipt=lambda: receipt, close=Mock())
            with patch.object(U, "_load_record", return_value=(root, record, {"model": root / "model"})), \
                    patch.object(U, "_file"), patch.object(U, "native_evolution_frontier", return_value={"sha256": "p" * 64}), \
                    patch.object(U, "_read_json", return_value=baseline), \
                    patch.object(U, "validate_checkpoint_receipt", side_effect=lambda value: value), \
                    patch.object(U.UltraEvolutionCheckpointSource, "open", return_value=source), \
                    patch("omni_core.persistence.read_json", return_value={}), \
                    patch("omni_core.unlearning_fence.require_snapshot_source_fence"):
                with self.assertRaisesRegex(ValueError, "exact proof required"):
                    U.prepare_runtime_selection(manager, "candidate", "promote", "operation")
            self.assertEqual(manager._load_nap_training.call_args.kwargs,
                {"state_checksum": "c" * 64, "metadata_sha256": "c" * 64, "evaluation": evaluation})
            source.close.assert_called_once()


class WorkerNapRoutingTests(unittest.TestCase):
    def method(self):
        source = ast.parse((ROOT / "engine/worker.py").read_text())
        method = next(node for node in ast.walk(source) if isinstance(node, ast.FunctionDef) and node.name == "evolution_propose")
        namespace = {"__builtins__": __builtins__, "RpcFault": ValueError,
            "_number": lambda value: value, "learning_phase": lambda *_: nullcontext()}
        tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), "worker-nap-routing-extracted", "exec"), namespace)
        return namespace["evolution_propose"], namespace

    def test_invalid_nap_options_reject_before_job_admission(self):
        method, _globals = self.method()
        worker = SimpleNamespace(_job=Mock(side_effect=AssertionError("invalid request reached a job")))
        for options in ({"nap": "yes"}, {"napDevelopment": []}, {"nap": True, "latentReplay": True},
                {"nap": True, "architectureChange": {}}, {"nap": True, "weightPatch": {}}):
            with self.subTest(options=options), self.assertRaises(ValueError): method(worker, options, "request")
        worker._job.assert_not_called()

    def test_worker_forwards_nap_and_development_only_for_explicit_operation(self):
        method, namespace = self.method()
        brain = SimpleNamespace(_learning_cancel_check=lambda: False)
        manager = SimpleNamespace(propose=Mock(return_value={"status": "rejected"}))
        namespace["NeuralEvolutionManager"] = lambda actual: manager if actual is brain else None
        worker = SimpleNamespace(_job=lambda *_: (brain, "job", None), _outer_learning_scope=lambda *_: nullcontext(),
            _job_complete=Mock())
        declarations = [{"path": "explicit-source", "records": 2}]
        method(worker, {"nap": True, "napDevelopment": declarations}, "request")
        self.assertTrue(manager.propose.call_args.kwargs["nap"])
        self.assertIs(manager.propose.call_args.kwargs["nap_development"], declarations)
        method(worker, {}, "ordinary")
        self.assertNotIn("nap", manager.propose.call_args.kwargs)
        self.assertNotIn("nap_development", manager.propose.call_args.kwargs)


if __name__ == "__main__": unittest.main()
