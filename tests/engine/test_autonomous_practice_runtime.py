"""Production practice orchestration with inert policy/learning seams.

No brain is constructed, loaded, trained, generated from, or evaluated here.
Actual fixture/verifier and native-head math have their own component tests.
"""
from contextlib import ExitStack, nullcontext
import ast
import copy
import hashlib
import importlib
import json
import os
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

    def test_default_manifest_includes_markdown_without_obsoleting_legacy_evidence(self):
        self.assertEqual([row["family"] for row in self.prepared["trainingTasks"]], ["json-ledger", "csv-repair", "markdown-brief"])
        self.assertEqual(len(self.prepared["holdoutTasks"]), 6)
        legacy = {key: copy.deepcopy(value) for key, value in self.prepared.items() if key != "manifestSha256"}
        legacy["version"] = 1
        for key in ("trainingTasks", "holdoutTasks"):
            legacy[key] = [row for row in legacy[key] if row["family"] != "markdown-brief"]
        legacy["manifestSha256"] = N._sha(legacy)
        self.assertIs(N.validate_prepared(legacy), legacy)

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

    def test_owner_pack_freezes_hash_pinned_external_input_and_verifier_files(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory).resolve()
            self.brain.storage_path = private / "brain"
            self.brain.storage_path.mkdir()
            self.brain.brain_id = "practice-owner"
            (private / "fixtures").mkdir()

            def reference(name, value):
                raw = value.encode("utf-8")
                path = f"fixtures/{name}.txt"
                (private / path).write_bytes(raw)
                return {"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

            def case(label):
                return {"instruction": "Read the fixture and write its handover.", "inputs": {
                    "source/note.txt": reference(f"{label}-input", f"Approved note: {label}")},
                    "expectedOutputs": {"report/handover.txt": reference(f"{label}-expected", f"Reviewed: {label}")}}

            path = private / "practice.json"
            pack = {"format": "omni-owner-practice-pack", "version": 2, "families": [
                {"id": "owner-handover", "training": case("train"), "holdouts": [case("first"), case("second")]}
            ]}

            def pin():
                raw = json.dumps(pack).encode("utf-8")
                path.write_bytes(raw)
                os.environ["OMNI_OWNER_PRACTICE_PACK"] = "practice-owner:" + hashlib.sha256(raw).hexdigest()

            with patch.dict(os.environ, {"OMNI_OWNER_PRACTICE_PACK_PATH": str(path)}, clear=True):
                pin()
                prepared = N.prepare_practice(self.brain)
                case = prepared["trainingTasks"][0]["ownerCase"]
                self.assertEqual(case["inputs"], {"source/note.txt": "Approved note: train"})
                self.assertEqual(case["expectedOutputs"], {"report/handover.txt": "Reviewed: train"})
                self.assertNotIn("ownerCase", N.public_practice_evidence(prepared)["trainingTasks"][0])
                (private / "fixtures/train-input.txt").write_bytes(b"changed owner source")
                with self.assertRaisesRegex(ValueError, "pinned"):
                    N.prepare_practice(self.brain)
                self.assertIs(N.validate_prepared(prepared), prepared)
                pack["families"][0]["training"]["inputs"]["source/note.txt"]["path"] = "../outside.txt"
                pin()
                with self.assertRaisesRegex(ValueError, "relative"):
                    N.prepare_practice(self.brain)
                reference_file = pack["families"][0]["training"]["inputs"]["source/note.txt"]
                reference_file["path"] = "brain/owned.txt"
                pin()
                with self.assertRaisesRegex(ValueError, "writable storage"):
                    N.prepare_practice(self.brain)
                if os.name != "nt":
                    (private / "alias").symlink_to(private / "fixtures", target_is_directory=True)
                    reference_file["path"] = "alias/train-input.txt"
                    pin()
                    with self.assertRaisesRegex(ValueError, "symbolic"):
                        N.prepare_practice(self.brain)

    def test_private_owner_pack_freezes_disjoint_file_jobs_on_ordinary_practice(self):
        def case(value):
            return {"instruction": "Make a checklist for this note.", "inputs": {"note.txt": value},
                "expectedOutputs": {"list.md": "- [ ] " + value},
                "outputComparisons": {"list.md": "text-line-multiset"}}
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory).resolve()
            self.brain.storage_path = private / "brain"
            self.brain.storage_path.mkdir()
            self.brain.brain_id = "practice-owner"
            file = private / "practice-task-pack.json"
            pack = {"format": "omni-owner-practice-pack", "version": 1, "families": [
                {"id": "owner-checklist", "training": case("training"), "holdouts": [case("first"), case("second")]}
            ]}
            file.write_text(json.dumps(pack), encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertIn("markdown-brief", [row["family"] for row in N.prepare_practice(self.brain)["trainingTasks"]])
                os.environ["OMNI_OWNER_PRACTICE_PACK"] = "practice-owner:" + hashlib.sha256(file.read_bytes()).hexdigest()
                os.environ["OMNI_OWNER_PRACTICE_PACK_PATH"] = str(file)
                frozen = N.prepare_practice(self.brain)
                self.assertEqual(frozen["version"], 2)
                self.assertEqual([row["family"] for row in frozen["trainingTasks"]], ["owner-checklist"])
                self.assertEqual(len(frozen["holdoutTasks"]), 2)
                self.assertIs(N.validate_prepared(frozen), frozen)
                owner_write = self.brain.storage_path / file.name
                owner_write.write_bytes(file.read_bytes())
                with patch.dict(os.environ, {"OMNI_OWNER_PRACTICE_PACK_PATH": str(owner_write)}):
                    with self.assertRaisesRegex(ValueError, "outside"):
                        N.prepare_practice(self.brain)
                pack["families"][0]["holdouts"][0] = case("training")
                file.write_text(json.dumps(pack), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "pinned bytes"):
                    N.prepare_practice(self.brain)
                os.environ["OMNI_OWNER_PRACTICE_PACK"] = "practice-owner:" + hashlib.sha256(file.read_bytes()).hexdigest()
                with self.assertRaisesRegex(ValueError, "overlap"):
                    N.prepare_practice(self.brain)

    def test_private_derived_holdout_is_fenced_before_practice_can_start(self):
        def case(numbers):
            check = {"path": ["total"], "op": "equals-input-reduction", "source": "items.json",
                     "inputPath": [], "reduction": "sum", "itemPath": []}
            return {"instruction": "Total the recorded JSON item sizes.", "inputs": {"items.json": json.dumps(numbers)},
                "expectedOutputs": {"summary.json": json.dumps({"checks": [check]})},
                "outputComparisons": {"summary.json": "json-checks"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.brain.storage_path = root / "brain"
            self.brain.storage_path.mkdir()
            self.brain.brain_id = "practice-owner"
            file = root / "pack.json"
            file.write_text(json.dumps({"format": "omni-owner-practice-pack", "version": 1, "families": [
                {"id": "owner-reduction", "training": case([10, 21]), "holdouts": [case([14, 47]), case([1379, 2803])]}
            ]}), encoding="utf-8")
            blocked = hashlib.sha256(b"4182").hexdigest()
            def reject_derived(_brain, *, hashes):
                if blocked in hashes:
                    raise RuntimeError("forgotten derived value")
            self.fence.reject_source = reject_derived
            with patch.dict(os.environ, {"OMNI_OWNER_PRACTICE_PACK": "practice-owner:" + hashlib.sha256(file.read_bytes()).hexdigest(),
                    "OMNI_OWNER_PRACTICE_PACK_PATH": str(file)}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "forgotten derived value"):
                    N.prepare_practice(self.brain)

    def test_public_evolution_record_never_echoes_owner_verifier_files(self):
        source = {"practiceRequested": True, "practiceTrainingProofSha256": "a" * 64,
            "training": {"practice": {"discovery": [{"task": {"family": "owner-notes", "seed": 17,
                "contractSha256": "b" * 64, "ownerCase": {"expectedOutputs": {"notes.md": "private"}}},
                "strictSuccess": True}]}}}
        review = N.public_practice_evidence(source)
        self.assertNotIn("private", json.dumps(review))
        self.assertIn("private", json.dumps(source))
        self.assertEqual(review["practiceTrainingProofSha256"], "a" * 64)
        self.assertTrue(review["training"]["practice"]["discovery"][0]["strictSuccess"])

    def test_unlearning_fence_rejects_generated_practice_text(self):
        def excluded(_brain, **_): raise RuntimeError("excluded")
        self.fence.reject_source = excluded
        with self.assertRaisesRegex(RuntimeError, "excluded"): N._tokens(self.brain, "private forgotten content")

    def test_owner_pack_cannot_require_exact_forgotten_literals_inside_hidden_rules(self):
        secret = "excluded exact fixture value"
        digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        def reject(_brain, *, hashes=(), **_):
            if digest in hashes: raise RuntimeError("excluded verifier source")
        self.fence.reject_source = reject
        self.fence.require_brain_source_fence = lambda _brain: {"revision": 4, "selectionSha256": "d" * 64,
            "selected": [{"spans": [{"start": 5, "end": 5 + len(secret), "textSha256": digest}]}]}
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory).resolve()
            self.brain.storage_path = private / "brain"; self.brain.storage_path.mkdir()
            self.brain.brain_id = "practice-owner"
            file = private / "pack.json"
            for mode, rule, allowed in (
                    ("text-checks", {"op": "contains", "text": secret}, False),
                    ("text-checks", {"op": "ordered", "texts": ["Heading", secret]}, False),
                    ("text-checks", {"op": "occurrences", "text": secret, "min": 1, "max": 2}, False),
                    ("json-checks", {"op": "equals", "path": ["result"], "value": {"nested": [secret]}}, False),
                    ("text-checks", {"op": "not-contains", "text": secret}, True),
                    ("text-checks", {"op": "occurrences", "text": secret, "min": 0, "max": 0}, True)):
                with self.subTest(mode=mode, rule=rule["op"]):
                    case = {"instruction": "Write a safe brief.", "inputs": {"notes.txt": "Fixture input"},
                        "expectedOutputs": {"brief.txt": json.dumps({"checks": [rule]})}, "outputComparisons": {"brief.txt": mode}}
                    pack = {"format": "omni-owner-practice-pack", "version": 1, "families": [
                        {"id": "owner-safe-brief", "training": case,
                         "holdouts": [{**case, "inputs": {"notes.txt": f"Independent input {index}"}} for index in (1, 2)]}]}
                    raw = json.dumps(pack).encode("utf-8"); file.write_bytes(raw)
                    with patch.dict(os.environ, {"OMNI_OWNER_PRACTICE_PACK_PATH": str(file),
                            "OMNI_OWNER_PRACTICE_PACK": "practice-owner:" + hashlib.sha256(raw).hexdigest()}):
                        if allowed:
                            self.assertEqual(N.prepare_practice(self.brain)["trainingTasks"][0]["family"], "owner-safe-brief")
                        else:
                            with self.assertRaisesRegex(RuntimeError, "excluded"): N.prepare_practice(self.brain)

    def test_practice_rejects_an_excluded_unicode_span_inside_otherwise_valid_text(self):
        secret = "clé privée"
        fence = {"revision": 4, "selectionSha256": "d" * 64, "selected": [{"spans": [
            {"start": 15, "end": 15 + len(secret), "textSha256": hashlib.sha256(secret.encode()).hexdigest()}]}]}
        self.fence.require_brain_source_fence = lambda _brain: fence
        self.assertTrue(N._tokens(self.brain, "active = true # unrelated note"))
        with self.assertRaisesRegex(RuntimeError, "excluded"):
            N._tokens(self.brain, "active = true # a comment with a " + secret + " embedded in it")

    def test_practice_checks_excluded_text_next_to_unpaired_json_surrogates(self):
        from tests.engine.test_autonomous_practice_tasks import Policy
        tasks = importlib.import_module(PACKAGE + ".autonomous_practice_tasks")
        secret = "clé privée"
        digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        self.fence.require_brain_source_fence = lambda _brain: {"revision": 4, "selectionSha256": "d" * 64,
            "selected": [{"spans": [{"start": 3, "end": 3 + len(secret), "textSha256": digest}]}]}
        contract = tasks.create_owner_practice_contract(17, "owner-safe-result", {
            "instruction": "Submit the approved result.", "inputs": {}, "expectedAnswer": "{}",
            "answerComparison": "json-value"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.brain.resource_policy = Policy(root)
            with tasks.PracticeAttempt(root / "attempt", contract, self.brain.resource_policy,
                    source_guard=lambda values: N._fence_bytes(self.brain, values)) as attempt:
                with self.assertRaisesRegex(RuntimeError, "excluded"):
                    attempt.execute({"action": "submit", "content":
                        r'{"note":"before\ud800 prefix cl\u00e9 priv\u00e9e suffix \udfffafter"}'})
                self.assertEqual(list(attempt.workspace.iterdir()), [])
                self.assertEqual(list((attempt.directory / "events").iterdir()), [])
                self.assertTrue(attempt.execute({"action": "submit", "content": "{}"})["ok"])
                self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_practice_refuses_to_record_text_after_a_source_policy_change(self):
        before = {"revision": 3, "selectionSha256": "a" * 64, "selected": []}
        after = {"revision": 4, "selectionSha256": "b" * 64, "selected": []}
        reads = iter((before, after))
        self.fence.require_brain_source_fence = lambda _brain: next(reads)
        with self.assertRaisesRegex(RuntimeError, "exclusions changed"):
            N._tokens(self.brain, "This input needs the new source review.")

    def test_raw_practice_payload_is_fenced_before_writing_or_recording_a_turn(self):
        from tests.engine.test_autonomous_practice_tasks import Policy
        tasks = importlib.import_module(PACKAGE + ".autonomous_practice_tasks")
        task = self.prepared["trainingTasks"][0]
        contract = tasks.practice_contract_for_task(task)
        read_name, read_raw = contract._inputs[0]
        secret = "exact excluded practice text"
        cases = [
            ({"action": "write", "path": "audit.json", "content": secret}, secret.encode("utf-8")),
            ({"action": "plan", "content": secret}, secret.encode("utf-8")),
            ({"action": "read", "path": read_name}, read_raw),
            ({"action": "invalid", "nested": {"payload": [secret]}}, secret.encode("utf-8")),
        ]
        for action, raw in cases:
            with self.subTest(action=action["action"]), tempfile.TemporaryDirectory() as directory:
                digest = hashlib.sha256(raw).hexdigest()
                blocked = set()

                def reject(_brain, *, hashes=(), **_):
                    if blocked.intersection(hashes):
                        raise RuntimeError("excluded raw practice source")

                self.fence.reject_source = reject

                class InertPolicy:
                    policy_sha256 = "c" * 64
                    def __init__(self, *_args, **_kwargs): pass
                    def __enter__(self): return self
                    def __exit__(self, *_): return False
                    def sample(self, *_args, turn_id, **_):
                        # The exclusion can appear after a valid private copy
                        # was admitted, but before its next observed action.
                        blocked.add(digest)
                        return types.SimpleNamespace(action=action if turn_id == "0" else {"action": "finish"})
                    def validate_decision(self, decision, _action):
                        return {"policySha256": self.policy_sha256,
                                "decisionSha256": "d" * 64 if decision.action is action else "e" * 64}
                    def finish(self, _proof): pass

                policy = types.ModuleType(PACKAGE + ".autonomous_practice_policy")
                policy.PracticePolicySession = InertPolicy
                root = Path(directory)
                self.brain.resource_policy = Policy(root)
                with patch.dict(sys.modules, {policy.__name__: policy}), ExitStack() as stack:
                    with self.assertRaisesRegex(RuntimeError, "excluded raw practice source"):
                        N._episode(self.brain, root, task, self.prepared, stack, purpose="fixture")
                self.assertFalse(list(root.glob("practice/*/events/*.json")))
                self.assertFalse(list(root.glob("practice/*/workspace/audit.json")))

    def test_changed_source_exclusions_invalidate_credit_before_the_update(self):
        current = {"revision": 1, "selectionSha256": "a" * 64}
        self.fence.require_brain_source_fence = lambda _brain: dict(current)
        events = []

        def exclude_during_practice(_percent, _text):
            current.update(revision=2, selectionSha256="b" * 64)

        with self._policy(events, True), patch.object(N, "_episode", self._episode(False, events)):
            with self.assertRaisesRegex(RuntimeError, "source exclusions changed"):
                N.run_practice(self.brain, "/unused", self.prepared, progress=exclude_during_practice)
        self.assertEqual(self.brain.revision, 0)
        self.assertFalse(any(row[0] == "learn" for row in events))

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
        module.practice_policy_source_identity = lambda _: "c" * 64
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
        self.assertEqual([row[0] for row in events], ["discovery", "rewrite"] * 3 + ["learn"])
        self.assertTrue(all(row[2] == 0 for row in events))
        self.assertEqual(events[-1][1], ("reinforce", "verified-replay") * 3)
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
        with self._policy(events, False), patch.object(N, "_episode", self._episode(True, events)):
            result = N.evaluate_practice(self.brain, "/unused", self.prepared)
        self.assertEqual([row[1] for row in events], [row["seed"] for row in self.prepared["holdoutTasks"]])
        self.assertTrue(all(row[0] == "holdout" for row in events))
        self.assertEqual(result["strictSuccesses"], len(self.prepared["holdoutTasks"]))
        self.assertEqual(result["policySha256"], "c" * 64)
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


class UltraPracticeEvaluationBoundaryTests(unittest.TestCase):
    def test_ultra_practice_proof_receives_the_evaluators_cancellation_parameter(self):
        # Evaluate only the proof-call operand with the real evaluator signature; no checkpoint restore.
        path = Path(__file__).resolve().parents[2] / "engine/omni_core/ultra_native_evolution.py"
        evaluator = next(node for node in ast.parse(path.read_text()).body
                         if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
        call, = (node for node in ast.walk(evaluator) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "_load_practice_training")
        callback, = (keyword.value for keyword in call.keywords if keyword.arg == "cancel_check")
        expression = ast.Expression(ast.Lambda(args=evaluator.args, body=callback))
        resolve = eval(compile(ast.fix_missing_locations(expression), str(path), "eval"), {"__builtins__": {}})
        def cancel_check(): return True
        self.assertIs(resolve(None, "candidate", cancel_check=cancel_check), cancel_check)


if __name__ == "__main__": unittest.main()
