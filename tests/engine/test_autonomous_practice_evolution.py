"""Constructor-free practice candidate/evaluator/promotion routing contracts.

Native policy learning and real task-file proof have their separate component
suites. These tests never construct/load/run a real brain or use user data.
"""
from contextlib import ExitStack, nullcontext
import copy
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from omni_core import evolution as E
from omni_core import ultra_native_evolution as U
from omni_core import autonomous_practice as A
from omni_core.autonomous_practice_tasks import create_owner_practice_contract, practice_contract_for_task
from omni_core.persistence import atomic_write_json
from tests.engine import test_native_evolution_statistics as statistics_fixtures


def prepared_manifest():
    brain = SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()))
    with patch("omni_core.unlearning_fence.require_brain_source_fence"):
        return A.prepare_practice(brain)


def outcome(prepared, successes, prefix):
    episodes = []
    for index, task in enumerate(prepared["holdoutTasks"]):
        contract = practice_contract_for_task(task)
        identity = prefix + str(index).zfill(31)
        episodes.append({"task": copy.deepcopy(task), "samplingSeed": int(E._json_sha256([contract.digest, "holdout"])[:13], 16),
            "contractSha256": contract.digest, "fixtureSha256": contract.fixture_sha256, "verifierSha256": contract.verifier_sha256,
            "policyBound": True, "policySha256": "a" * 64, "strictSuccess": index in successes,
            "passedChecks": 3 if index in successes else 1, "totalChecks": 3, "attemptId": identity,
            "attemptPath": "practice/holdout-" + identity, "terminalReason": "actor-finish",
            "trajectorySha256": "b" * 64, "outputSha256": "c" * 64})
    return {"complete": True, "manifestSha256": prepared["manifestSha256"], "policySha256": "a" * 64,
        "episodes": episodes, "strictSuccesses": len(successes)}


class PracticeProposalBoundaryTests(unittest.TestCase):
    def manager(self):
        manager = E.NeuralEvolutionManager.__new__(E.NeuralEvolutionManager)
        manager.brain, manager.engine_path = object(), Path("inert-engine")
        manager._propose_impl = Mock(return_value={"status": "inert"})
        return manager

    def test_ordinary_and_nap_routes_do_not_import_or_prepare_practice(self):
        manager = self.manager()
        with patch.dict(sys.modules, {"omni_core.autonomous_practice": None}):
            self.assertEqual(manager.propose(texts=["ordinary"], epochs=2), {"status": "inert"})
        self.assertNotIn("practice_prepared", manager._propose_impl.call_args.kwargs)

    def test_autonomous_preflight_needs_no_user_holdout_registration(self):
        manager, events = self.manager(), []
        module = ModuleType("omni_core.autonomous_practice"); prepared = {"manifestSha256": "frozen"}
        module.prepare_practice = Mock(side_effect=lambda *_a, **_k: events.append("prepare") or prepared)
        manager._propose_impl.side_effect = lambda **kwargs: events.append("candidate") or kwargs
        with patch.dict(sys.modules, {"omni_core.autonomous_practice": module}), \
                patch.object(E, "assert_architecture_quiescent", side_effect=lambda *_: events.append("quiescent")), \
                patch.object(E, "load_registered_geometry_holdouts", side_effect=AssertionError("user setup required")):
            result = manager.propose(practice=True)
        self.assertEqual(events, ["quiescent", "prepare", "candidate"])
        self.assertIs(result["practice_prepared"], prepared)

    def test_incompatible_or_ignored_practice_inputs_fail_before_any_candidate(self):
        for options in ({"practice": 1}, {"practice": "yes"}, {"practice": True, "nap": True},
                {"practice": True, "texts": ["user"]}, {"practice": True, "source_ids": ["source"]},
                {"practice": True, "epochs": 2}, {"practice": True, "epochs": True},
                {"practice": True, "latent_replay": True}, {"practice": True, "weight_patch": {}},
                {"practice": True, "architecture_change": {}}, {"practice": True, "geometry_holdouts": {}}):
            manager = self.manager()
            with self.subTest(options=options), self.assertRaises(ValueError): manager.propose(**options)
            manager._propose_impl.assert_not_called()

    def test_identity_cannot_be_stripped_or_relabelled_as_nap_or_ordinary(self):
        training = {"practice": {"completed": True}}
        record = {"practiceRequested": True, "practice": training["practice"], "training": training}
        baseline = {"practiceBefore": {}, "practiceManifest": {}}
        self.assertTrue(E._practice_candidate(record, baseline)); self.assertFalse(E._practice_candidate({}, {}))
        for wrong in ({}, {**record, "practiceRequested": False}, {**record, "napRequested": True}, {**record, "practice": {}}):
            with self.assertRaises(ValueError): E._practice_candidate(wrong, baseline)


class PracticeEvaluationGateTests(unittest.TestCase):
    def test_owner_defined_holdouts_still_gate_improvement_with_the_same_frozen_cases(self):
        def selected(seed, note):
            family = "owner-checklist"
            case = {"instruction": "Make a checklist.", "inputs": {"note.txt": note},
                "expectedOutputs": {"list.md": "- [ ] " + note}}
            contract = create_owner_practice_contract(seed, family, case)
            return {"family": family, "seed": seed, "ownerCase": case, "contractSha256": contract.digest}
        prepared = {**prepared_manifest(), "version": 2, "trainingTasks": [selected(1, "training")],
            "holdoutTasks": [selected(2, "first"), selected(3, "second")]}
        prepared["manifestSha256"] = A._sha({key: value for key, value in prepared.items() if key != "manifestSha256"})
        before, after = outcome(prepared, {0}, "a"), outcome(prepared, {0, 1}, "b")
        self.assertTrue(E._practice_evaluation_checks(prepared, before, after)["practiceStrictImprovement"])
        incompatible = copy.deepcopy(after)
        incompatible["episodes"][1]["task"]["ownerCase"]["expectedOutputs"]["list.md"] = "changed after evaluation"
        with self.assertRaisesRegex(ValueError, "whole-task verification evidence"):
            E._practice_evaluation_checks(prepared, before, incompatible)

    def test_real_contract_identity_and_paired_seed_require_strict_added_success_without_losing_one(self):
        prepared = prepared_manifest(); before = outcome(prepared, {0}, "a")
        for successes, expected in (({0, 1}, True), ({0}, False), ({1, 2}, False)):
            checks = E._practice_evaluation_checks(prepared, before, outcome(prepared, successes, "b"))
            self.assertEqual(all(checks.values()), expected)
        wrong = outcome(prepared, {0, 1}, "b"); wrong["episodes"][0]["samplingSeed"] += 1
        with self.assertRaises(ValueError): E._practice_evaluation_checks(prepared, before, wrong)

    def test_invalid_policy_terminal_or_reused_attempt_is_not_evaluation_evidence(self):
        prepared = prepared_manifest(); before = outcome(prepared, set(), "a")
        for field, value in (("policyBound", False), ("policySha256", "0" * 64),
                ("terminalReason", "cancelled"), ("attemptPath", "practice/../outside")):
            wrong = outcome(prepared, {0}, "b"); wrong["episodes"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): E._practice_evaluation_checks(prepared, before, wrong)
        with self.assertRaises(ValueError): E._practice_evaluation_checks(prepared, before, before)

    def evaluation_fixture(self, directory, *, registered=False, successes=(0,), capability=1.):
        fixture = statistics_fixtures.NativeStatisticsGates()
        manager, candidate, identity, location, record, baseline = fixture.fixture(directory, improved=False)
        prepared = prepared_manifest(); before, after = outcome(prepared, set(), "a"), outcome(prepared, set(successes), "b")
        baseline.update(practiceBefore={"proof": True}, practiceManifest=prepared, practiceHoldouts=before, parentParameterChecksum="0" * 64)
        if not registered: baseline.pop("geometryHoldouts")
        training = {"practice": {"completed": True}}
        record.update(practiceRequested=True, practice=training["practice"], training=training,
            practiceTrainingProofSha256="f" * 64, candidateParameterChecksum="d" * 64)
        candidate.resource_policy = object(); manager.brain.resource_policy = object(); manager.candidates_path = location.parent
        manager._load_practice_training = Mock(return_value={"candidateObjectiveLoss": .9})
        manager._capability_loss = lambda *_: capability
        return fixture, manager, candidate, identity, location, record, baseline, after

    def test_evaluate_uses_actual_practice_proof_and_does_not_forge_statistical_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture, manager, candidate, identity, _location, record, _baseline, after = self.evaluation_fixture(directory)
            with patch.object(E, "_practice_evaluation_metrics", return_value=after), \
                    patch("omni_core.autonomous_practice_proof.verify_practice_evaluation_files") as files:
                result = fixture.evaluate_stub(manager, candidate, identity)
            self.assertTrue(result["passed"]); self.assertTrue(result["checks"]["practiceStrictImprovement"])
            self.assertNotIn("statisticallySupportedImprovement", result["checks"])
            self.assertFalse(result["practiceRetentionCoverage"]["generalOldToolRetentionEstablished"])
            self.assertFalse(result["processMeasurement"]["statisticalConfidenceEstablished"])
            manager._load_practice_training.assert_called_once(); files.assert_called_once()
            self.assertEqual(record["status"], "evaluated")

    def test_existing_registered_holdouts_are_retained_even_when_their_scores_only_tie(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture, manager, candidate, identity, _location, _record, _baseline, after = self.evaluation_fixture(directory, registered=True)
            with patch.object(E, "_practice_evaluation_metrics", return_value=after), \
                    patch("omni_core.autonomous_practice_proof.verify_practice_evaluation_files"):
                result = fixture.evaluate_stub(manager, candidate, identity)
            self.assertTrue(result["passed"]); self.assertTrue(result["checks"]["practiceRegisteredHoldoutsPreserved"])
            self.assertIn("geometryHoldouts", result); self.assertFalse(result["pairedStatistics"]["passed"])
            self.assertTrue(result["practiceRetentionCoverage"]["registeredHoldoutsAlsoUsed"])

    def test_no_strict_gain_or_changed_existing_capability_rejects_candidate(self):
        for successes, capability in (((), 1.), ((0,), 1.00001)):
            with tempfile.TemporaryDirectory() as directory:
                fixture, manager, candidate, identity, _location, record, _baseline, after = self.evaluation_fixture(
                    directory, successes=successes, capability=capability)
                with patch.object(E, "_practice_evaluation_metrics", return_value=after), \
                        patch("omni_core.autonomous_practice_proof.verify_practice_evaluation_files"):
                    result = fixture.evaluate_stub(manager, candidate, identity)
                self.assertFalse(result["passed"]); self.assertEqual(record["status"], "rejected")

    def test_promotion_requires_practice_proof_before_any_checkpoint_write(self):
        with tempfile.TemporaryDirectory() as directory:
            _fixture, manager, _candidate, identity, _location, record, _baseline, _after = self.evaluation_fixture(directory)
            evaluation = {"passed": True, "architecture": {"expertCount": 0}}
            record.update(status="evaluated", evaluation=evaluation, parentParameterChecksum="p" * 64, parentStateChecksum="a" * 64)
            manager.brain.parameter_checksum = lambda: "p" * 64
            manager._verify_native_promotion_evidence = Mock(return_value=evaluation)
            manager._load_practice_training = Mock(side_effect=ValueError("practice proof required"))
            with patch.object(E, "assert_architecture_quiescent"), patch.object(E, "_bundle_checksum", side_effect=["a" * 64, "b" * 64]), \
                    patch.object(E, "_architecture_signature", return_value=evaluation["architecture"]), \
                    patch("omni_core.unlearning_fence.require_snapshot_source_fence"), \
                    patch.object(E, "_copy_atomic", side_effect=AssertionError("unverified publication")):
                with self.assertRaisesRegex(ValueError, "practice proof required"): manager.promote(identity)


class PracticeProofCustodyTests(unittest.TestCase):
    def test_measurement_hash_and_promotion_binding_include_owned_evidence_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manager = E.NeuralEvolutionManager.__new__(E.NeuralEvolutionManager)
            manager.brain = SimpleNamespace(resource_policy=object()); manager.baselines_path = root; manager.candidates_path = root / "candidates"
            helper = ModuleType("omni_core.autonomous_practice_proof")
            helper.seal_practice_training = Mock(return_value={"actualNativeProof": True})
            helper.verify_practice_training = Mock(); helper.verify_practice_proof_bindings = Mock()
            baseline = {"practiceBefore": {}, "practiceManifest": {}, "benchmarkSha256": "b" * 64}
            training = {"practice": {"completed": True}}
            with patch.dict(sys.modules, {"omni_core.autonomous_practice_proof": helper}):
                digest = manager._seal_practice_training("candidate", object(), {}, training, baseline,
                    state_checksum="s" * 64, metadata_sha256="m" * 64, metrics={"objectiveLoss": 1., "capabilityLoss": 1., "retentionLoss": 1.})
                record = {"practiceRequested": True, "practice": training["practice"], "training": training, "practiceTrainingProofSha256": digest}
                evaluation = {"practiceTrainingProofSha256": digest, "checks": dict.fromkeys(E.PRACTICE_CHECKS, True)}
                manager._load_practice_training("candidate", record, baseline, state_checksum="s" * 64, metadata_sha256="m" * 64, evaluation=evaluation)
                self.assertEqual(helper.verify_practice_proof_bindings.call_args.kwargs["evidence_directory"], root / "candidates" / "candidate")
                self.assertIs(helper.verify_practice_proof_bindings.call_args.kwargs["resource_policy"], manager.brain.resource_policy)
                value = E.read_json(root / "candidate.practice.json"); value["candidateObjectiveLoss"] = 0.
                atomic_write_json(root / "candidate.practice.json", value)
                with self.assertRaisesRegex(ValueError, "independently recorded"):
                    manager._load_practice_training("candidate", record, baseline, state_checksum="s" * 64, metadata_sha256="m" * 64)


class UltraPracticeRoutingTests(unittest.TestCase):
    def run_proposal(self, directory, *, complete):
        root = Path(directory).resolve(); events, record = [], {}
        manager = SimpleNamespace(candidates_path=root / "candidates", baselines_path=root / "baselines", engine_path=root / "live" / "engine")
        manager.brain = SimpleNamespace(brain_id="inert", storage_path=root, resource_policy=object(), training_sources=[],
            save=lambda: events.append("save-parent"), parameter_checksum=lambda: "a" * 64, events=SimpleNamespace(append=Mock()))
        paths = {name: root / "native" / name for name in ("stable", "working", "model", "evaluation")}
        manager._baseline_paths = lambda *_: (root / "manifest.json", root / "anchors.bin")
        manager._latent_anchors = lambda *_: SimpleNamespace(shape=(2, 3))
        parameter = ["a" * 64]
        candidate = SimpleNamespace(config=SimpleNamespace(idea_dim=3), parameter_checksum=lambda: parameter[0], save=lambda: events.append("save-candidate"))
        receipt = {"metadataSha256": "m" * 64, "physicalCheckpointBytes": 0}
        source = SimpleNamespace(receipt=lambda: receipt, validate=lambda: None, close=lambda: None, engine=paths["stable"] / "engine")
        custody = SimpleNamespace(brain=candidate, snapshot_current=lambda *_: source, validate=lambda: None, close=lambda: None)
        manager._seal_practice_training = Mock(side_effect=lambda *_a, **_k: events.append("seal") or "f" * 64)
        prepared = {"frozen": "contracts"}
        runner = ModuleType("omni_core.autonomous_practice"); runner.validate_prepared = lambda value: value
        def run(actual, _location, value, **_kwargs):
            self.assertIs(actual, candidate); self.assertIs(value, prepared); events.append("practice")
            if complete: parameter[0] = "c" * 64
            return {"promoted": complete, "steps": int(complete), "allRequestedWindowsCompleted": complete,
                "practice": {"completed": complete, "sameBrain": True, "noCritic": True, "architectureChanged": False,
                    **({} if complete else {"reason": "No verified whole-task success"})}}
        runner.run_practice = run
        proof = ModuleType("omni_core.autonomous_practice_proof"); proof.capture_practice_baseline = Mock(return_value={"nativeBefore": True})
        def update(_manager, _directory, **values): record.update(values); return dict(record)
        with ExitStack() as owned:
            owned.enter_context(patch.dict(sys.modules, {"omni_core.autonomous_practice": runner, "omni_core.autonomous_practice_proof": proof}))
            for name, replacement in {"_require_native": lambda *_: None, "assert_architecture_quiescent": lambda *_: None,
                    "load_registered_geometry_holdouts": Mock(side_effect=AssertionError("practice demanded user holdouts")),
                    "native_evolution_frontier": lambda _brain: {"sha256": parameter[0]}, "_paths": lambda *_: (root / "native", paths),
                    "_record": update, "_read_only_measurement": lambda *_: nullcontext(), "_metrics": lambda *_a, **_k:
                        {"objectiveLoss": 1., "capabilityLoss": 1., "retentionLoss": 1.}, "_geometry": lambda *_: {"geometry": "same"},
                    "_insert": lambda *_: None, "_write_json": lambda *_: None,
                    "_train": Mock(side_effect=AssertionError("ordinary learner used for practice"))}.items():
                owned.enter_context(patch.object(U, name, replacement))
            owned.enter_context(patch.object(U.UltraEvolutionCheckpointSource, "stage", return_value=source))
            owned.enter_context(patch.object(U.UltraEvolutionPrivateStage, "restore", return_value=custody))
            owned.enter_context(patch.object(E, "_file_sha256", return_value="b" * 64))
            owned.enter_context(patch.object(E, "_practice_evaluation_metrics", return_value={"baseline": "real elsewhere"}))
            result = U.propose(manager, practice_prepared=prepared)
        return result, events, manager

    def test_real_ultra_branch_uses_own_candidate_and_proof_without_user_registration(self):
        with tempfile.TemporaryDirectory() as directory: result, events, manager = self.run_proposal(directory, complete=True)
        self.assertEqual(result["status"], "ready"); self.assertTrue(result["practiceRequested"])
        self.assertEqual(result["practiceTrainingProofSha256"], "f" * 64)
        self.assertEqual(events, ["save-parent", "practice", "save-candidate", "seal"])
        manager._seal_practice_training.assert_called_once()

    def test_failed_discovery_is_a_rejected_noop_not_a_ready_candidate(self):
        with tempfile.TemporaryDirectory() as directory: result, _events, manager = self.run_proposal(directory, complete=False)
        self.assertEqual(result["status"], "rejected"); self.assertEqual(result["reason"], "No verified whole-task success")
        self.assertNotIn("practiceTrainingProofSha256", result); manager._seal_practice_training.assert_not_called()


if __name__ == "__main__": unittest.main()
