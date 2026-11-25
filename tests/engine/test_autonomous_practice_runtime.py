"""Production practice orchestration with inert policy/learning seams.

No brain is constructed, loaded, trained, generated from, or evaluated here.
Actual fixture/verifier and native-head math have their own component tests.
"""
from contextlib import ExitStack, nullcontext
import ast
import copy
import importlib
from pathlib import Path
import sys
import tempfile
import types
from typing import Any, Dict, Optional
import unittest
from unittest.mock import patch


PACKAGE = "_omni_practice_runtime_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
N = importlib.import_module(PACKAGE + ".autonomous_practice")


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.brain = types.SimpleNamespace(config=types.SimpleNamespace(learning_rate=.1, max_seq_len=8192),
            revision=0, counters={"training_steps": 0}, resource_policy=types.SimpleNamespace(reserve_ram=lambda *_: nullcontext()),
            tokenizer=types.SimpleNamespace(encode=lambda text, add_bos: ([1] if add_bos else []) + list(text.encode("utf-8"))))
        self.brain.parameter_checksum = lambda: ("a" if self.brain.revision == 0 else "b") * 64
        self.fence = types.ModuleType(PACKAGE + ".unlearning_fence")
        self.fence.require_brain_source_fence = lambda _brain: None
        self.fence.reject_source = lambda _brain, **_: None
        self.modules = patch.dict(sys.modules, {self.fence.__name__: self.fence})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.prepared = N.prepare_practice(self.brain)

    def test_manifest_binds_disjoint_tasks_and_fixed_no_critic_recipe(self):
        self.assertIs(N.validate_prepared(self.prepared), self.prepared)
        seeds = [row["seed"] for key in ("trainingTasks", "holdoutTasks") for row in self.prepared[key]]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(self.prepared["recipe"]["noCritic"])
        self.assertEqual(self.prepared["recipe"]["gammaTurn"], 1)

    def test_manifest_tampering_and_train_holdout_overlap_rejected(self):
        for change in ("hash", "overlap", "critic", "unknown"):
            row = copy.deepcopy(self.prepared)
            if change == "hash": row["trainingTasks"][0]["seed"] += 1
            if change == "overlap": row["holdoutTasks"][0] = dict(row["trainingTasks"][0])
            if change == "critic": row["recipe"]["noCritic"] = False
            if change == "unknown": row["hostShell"] = True
            if change != "hash": row["manifestSha256"] = N._sha({key: value for key, value in row.items() if key != "manifestSha256"})
            with self.subTest(change=change), self.assertRaises(ValueError): N.validate_prepared(row)

    def test_context_does_not_silently_truncate(self):
        self.brain.config.max_seq_len = 5
        self.assertEqual(N._tokens(self.brain, "abc", completion=1), (1, 97, 98, 99))
        with self.assertRaisesRegex(ValueError, "no task history was truncated"):
            N._tokens(self.brain, "abcde")

    def test_unlearning_fence_rejects_generated_practice_text(self):
        def excluded(_brain, **_): raise RuntimeError("excluded")
        self.fence.reject_source = excluded
        with self.assertRaisesRegex(RuntimeError, "excluded"): N._tokens(self.brain, "private forgotten content")

    def test_cancelled_prepare_has_no_task_contract(self):
        with self.assertRaises(InterruptedError): N.prepare_practice(self.brain, cancelled=lambda: True)

    def _episode(self, success, events):
        def episode(_brain, _directory, task, prepared, stack, *, purpose, guide=None, cancelled=None):
            events.append((purpose, task["seed"], self.brain.revision, guide))
            receipt = {"task": task, "samplingSeed": task["seed"], "strictSuccess": success,
                "policyBound": True, "policySha256": "c" * 64, "completed": True}
            return object(), object(), receipt, {"instruction": "public task"}, [{"observation": "real result"}]
        return episode

    def _policy(self, events, change):
        module = types.ModuleType(PACKAGE + ".autonomous_practice_policy")
        module.select_practice_targets = lambda _: (("decoder.tool_route_head.internal_query", object()),)
        def learn(rows, **kwargs):
            events.append(("learn", tuple(row[2] for row in rows), self.brain.revision, kwargs["gamma_turn"]))
            if change: self.brain.revision += 1
            return {"nativeUpdate": {"applied": change, "changed": change}, "featureCoreFrozen": True}
        module.learn_practice_episodes = learn
        return patch.dict(sys.modules, {module.__name__: module})

    def test_failed_discovery_never_becomes_demonstration_or_claimed_improvement(self):
        events = []
        with self._policy(events, False), patch.object(N, "_episode", self._episode(False, events)), patch.object(N, "_runbook") as rewrite:
            result = N.run_practice(self.brain, "/unused", self.prepared)
        self.assertFalse(result["practice"]["completed"])
        self.assertFalse(result["promoted"])
        self.assertIn("reason", result["practice"])
        self.assertEqual(self.brain.counters["training_steps"], 0)
        rewrite.assert_not_called()
        self.assertTrue(all(mode == "reinforce" for mode in events[-1][1]))

    def test_rewrite_is_fresh_before_one_native_update_and_not_a_deployed_model(self):
        events = []
        with self._policy(events, True), patch.object(N, "_episode", self._episode(True, events)), patch.object(N, "_runbook",
                return_value=("private plan", {"reviewAccepted": True, "publicReplay": True})):
            result = N.run_practice(self.brain, "/unused", self.prepared)
        self.assertEqual([row[0] for row in events], ["discovery", "rewrite", "discovery", "rewrite", "learn"])
        self.assertTrue(all(row[2] == 0 for row in events))
        self.assertEqual(events[-1][1], ("reinforce", "verified-replay", "reinforce", "verified-replay"))
        self.assertTrue(result["practice"]["noCritic"])
        self.assertFalse(result["practice"]["architectureChanged"])
        self.assertFalse(result["practice"]["originalBrainPublished"])
        self.assertFalse(result["practice"]["improvementEstablished"])
        self.assertEqual(self.brain.counters["training_steps"], 1)

    def test_review_rejection_does_not_execute_or_teach_private_guidance(self):
        events = []
        with self._policy(events, True), patch.object(N, "_episode", self._episode(True, events)), patch.object(N, "_runbook",
                return_value=("bad plan", {"reviewAccepted": False, "publicReplay": True})):
            result = N.run_practice(self.brain, "/unused", self.prepared)
        self.assertNotIn("rewrite", [row[0] for row in events])
        self.assertTrue(all(not row["reviewAccepted"] for row in result["practice"]["rewrites"]))

    def test_holdout_uses_all_frozen_tasks_and_never_trains(self):
        events = []
        sampling = types.ModuleType(PACKAGE + ".nap_sampling")
        sampling.policy_source_identity = lambda _: "c" * 64
        with patch.dict(sys.modules, {sampling.__name__: sampling}), patch.object(N, "_episode", self._episode(True, events)):
            result = N.evaluate_practice(self.brain, "/unused", self.prepared)
        self.assertEqual([row[1] for row in events], [row["seed"] for row in self.prepared["holdoutTasks"]])
        self.assertTrue(all(row[0] == "holdout" for row in events))
        self.assertEqual(result["strictSuccesses"], len(self.prepared["holdoutTasks"]))
        self.assertTrue(result["parametersUnchanged"])

    def test_same_brain_reviewer_requires_exact_accept_and_host_leak_screen(self):
        for verdict, plan, accepted in (("ACCEPT", "read files then write outputs", True),
                ("maybe ACCEPT", "read files", False), ("ACCEPT", "open outcome.json", False)):
            with self.subTest(verdict=verdict, plan=plan), ExitStack() as stack, patch.object(N, "_generate",
                    side_effect=[types.SimpleNamespace(text=plan), types.SimpleNamespace(text=verdict)]):
                _, result = N._runbook(self.brain, {"instruction": "public"}, [], self.prepared["recipe"], 1, stack, None)
                self.assertEqual(result["reviewAccepted"], accepted)

    def test_actual_task_bridge_binds_turn_and_keeps_private_guide_separate(self):
        task_module = importlib.import_module(PACKAGE + ".autonomous_practice_tasks")
        calls = []
        class Lease:
            def bind_path(self, *_): pass
            def commit(self, **_): pass
            def release(self): pass
            def __enter__(self): return self
            def __exit__(self, *_): self.release()
        self.brain.resource_policy = types.SimpleNamespace(reserve_ram=lambda *_: Lease(), reserve_spill=lambda *_: Lease())
        class Session:
            policy_sha256 = "c" * 64
            def __init__(self, brain, routes, **_): self.brain = brain
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def sample(self, tokens, *, turn_id, guide_tokens):
                calls.append((tokens, turn_id, guide_tokens))
                self.decision = types.SimpleNamespace(action={"action": "finish"})
                return self.decision
            def validate_decision(self, decision, action):
                if decision is not self.decision or action != decision.action: raise ValueError("foreign")
                return {"policySha256": self.policy_sha256, "decisionSha256": "d" * 64}
            def finish(self, proof): task_module.require_verification(proof)
        policy = types.ModuleType(PACKAGE + ".autonomous_practice_policy")
        policy.PracticePolicySession = Session
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {policy.__name__: policy}), ExitStack() as stack:
            _, _, result, public, _ = N._episode(self.brain, directory, self.prepared["trainingTasks"][0],
                self.prepared, stack, purpose="discovery", guide="private guide")
            self.assertFalse(result["strictSuccess"])
            self.assertTrue(result["policyBound"])
            self.assertEqual(calls[0][1], "0")
            self.assertNotIn("verifierSha256", public)
            self.assertNotIn(b"private guide", bytes(calls[0][0][1:]))
            self.assertIn(b"private guide", bytes(calls[0][2]))


class WorkerBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        source = ast.parse(path.read_text())
        names = {"evolution_propose", "evolution_evaluate"}
        cls.methods = [node for parent in source.body if isinstance(parent, ast.ClassDef)
            for node in parent.body if isinstance(node, ast.FunctionDef) and node.name in names]

    def bound(self):
        calls = []
        class Fault(Exception):
            def __init__(self, code, message): super().__init__(message); self.code = code
        brain = types.SimpleNamespace(_learning_cancel_check=lambda: False)
        def propose(**kwargs): calls.append(("propose", kwargs)); return {"status": "rejected"}
        def evaluate(candidate, **kwargs): calls.append(("evaluate", candidate, kwargs)); return {"passed": False}
        namespace = {"Dict": Dict, "Any": Any, "Optional": Optional, "RpcFault": Fault,
            "NeuralEvolutionManager": lambda _: types.SimpleNamespace(propose=propose, evaluate=evaluate),
            "learning_phase": lambda *_: nullcontext(), "_number": float}
        exec(compile(ast.fix_missing_locations(ast.Module(body=self.methods, type_ignores=[])), "<worker-practice-boundary>", "exec"), namespace)
        stub = types.SimpleNamespace(_get=lambda _: brain,
            _job=lambda *_: calls.append(("job",)) or (brain, "job", None),
            _outer_learning_scope=lambda *_: nullcontext(), _job_complete=lambda *_: None)
        return namespace, stub, calls, brain, Fault

    def test_worker_routes_practice_and_rejects_mixed_requests_before_job(self):
        namespace, stub, calls, _, fault = self.bound()
        result = namespace["evolution_propose"](stub, {"practice": True}, "request")
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(calls[-1][1]["practice"])
        for params in ({"practice": 1}, {"practice": True, "nap": True},
                {"practice": True, "texts": ["user file"]}, {"practice": True, "geometryHoldouts": {}},
                {"practice": True, "latentReplay": True}, {"practice": True, "weightPatch": {}}):
            calls.clear()
            with self.subTest(params=params), self.assertRaises(fault): namespace["evolution_propose"](stub, params, "request")
            self.assertFalse(calls)

    def test_worker_forwards_evaluation_cancellation(self):
        namespace, stub, calls, brain, _ = self.bound()
        namespace["evolution_evaluate"](stub, {"candidateId": "candidate"}, "request")
        self.assertIs(calls[-1][2]["cancel_check"], brain._learning_cancel_check)


if __name__ == "__main__": unittest.main()
