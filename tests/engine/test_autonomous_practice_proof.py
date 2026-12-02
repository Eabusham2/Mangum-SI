"""Independent practice proof components, never a constructed/running brain.

Receipt decisions below are explicitly inert DATA, not sampled competence.
Task fixtures, filesystem effects, fixed verifiers and replay are real. Separate
tiny native-owner checks exercise geometry/plasticity/source preservation.
"""
from contextlib import nullcontext
import copy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omni_core import autonomous_practice_proof as P
from omni_core import autonomous_practice as R
from omni_core import autonomous_practice_tasks as T
from omni_core.autonomous_practice_policy import _ArgumentGrammar
from tests.engine.test_autonomous_practice_tasks import Policy


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def prepared():
    def row(family, seed):
        return {"family": family, "seed": seed, "contractSha256": T.create_practice_contract(seed, family).digest}
    result = {"format": R.METHOD, "version": R.EXPANDED_TASK_VERSION,
        "trainingTasks": [row(family, 11 + index) for index, family in enumerate(T.PRACTICE_FAMILIES)],
        "holdoutTasks": [row(family, 21 + index * 2 + sample) for index, family in enumerate(T.PRACTICE_FAMILIES) for sample in range(2)],
        "recipe": {"temperature": 1.0, "gammaTurn": 1.0, "baseline": 0.0, "maxArgumentBytes": 512,
            "runbookTokens": 384, "reviewTokens": 16, "creditMethod": "turn-boundary-monte-carlo-reinforce", "noCritic": True}}
    result["manifestSha256"] = P.proof_sha256(result)
    R.validate_prepared(result)
    return result


def native_state():
    paths = sorted("decoder." + part for part in ("tool_route_head.internal_query", "tool_route_head.candidate",
        "action_argument_head.condition", "action_argument_head.transition", "action_argument_head.output"))
    return {"family": "standard", "targets": [{"path": path, "family": "standard", "rows": 2, "columns": 2, "bias": False} for path in paths],
        "selectedOwners": [{"name": "0." + path.removeprefix("decoder."), "shape": [2, 2], "bias": False, "family": "standard"} for path in paths],
        "targetAliases": paths, "selectedParameterSha256": sha("selected-before"), "protectedParameterSha256": sha("protected"),
        "modelGraph": [{"path": "decoder", "class": "inert-protocol-fixture", "children": [], "dimensions": {}}],
        "nativeOwners": [], "tensorLayout": {}, "selectedContactPages": {}, "growth": None, "retainedAdditionalMemory": None}


def decision(action, contract, index, *, guided=False):
    routes = T.practice_routes(contract)
    route = 0 if action["action"] == "finish" else next(i + 1 for i, row in enumerate(routes) if row["action"] == action["action"])
    tokens, masks = [], []
    if route:
        arguments = {key: value for key, value in action.items() if key != "action"}
        tokens = list(json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()) + [256]
        grammar = _ArgumentGrammar(routes[route - 1]["inputSchema"])
        for token in tokens:
            masks.append(list(grammar.allowed())); grammar.accept(token)
    public, guide = [1, 17, index + 31], [88] if guided else []
    value = {"format": "omni-native-practice-decision-v1", "turnId": str(index), "ordinal": index,
        "publicTokens": public, "guideSha256": P.proof_sha256(guide), "guideTokenCount": len(guide),
        "actualPrefixSha256": P.proof_sha256(public + guide), "featureSha256": sha("guided" if guided else "public"),
        "publicFeatureSha256": sha("public"), "schemaFeatureSha256": sha("schema") if route else None,
        "routeIndex": route, "routeMask": list(range(len(routes) + 1)), "routeLogProbability": -1.5,
        "argumentTokens": tokens, "argumentMasks": masks, "argumentLogProbabilities": [-.5] * len(tokens),
        "temperature": 1., "action": copy.deepcopy(action), "valid": True,
        "reason": "sampled-typed-arguments" if route else "sampled-finish", "routesSha256": P.proof_sha256(routes)}
    return {**value, "policySha256": sha("original-policy"), "decisionSha256": P.proof_sha256(value)}


class PracticeProofCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        (self.directory / "practice").mkdir()
        self.policy = Policy(self.directory)
        self.sequence = 0
        self.prepared = prepared()

    def episode(self, task, purpose="discovery", *, success=True):
        self.sequence += 1
        path = "practice/" + purpose + "-" + format(self.sequence, "032x")
        contract = T.create_practice_contract(task["seed"], task["family"])
        decisions = []
        def validator(value, action):
            if value is not decisions[-1] or value["action"] != action:
                raise ValueError("not this inert decision DATA")
            return {"policySha256": value["policySha256"], "decisionSha256": value["decisionSha256"]}
        with T.PracticeAttempt(self.directory / path, contract, self.policy,
                policy_identity=sha("original-policy"), decision_validator=validator) as attempt:
            def send(action):
                value = decision(action, contract, len(decisions), guided=purpose == "rewrite")
                decisions.append(value)
                return attempt.execute(action, decision=value)
            if success:
                if task["family"] == "json-ledger":
                    accounts = json.loads(send({"action": "read", "path": "accounts.json"})["content"])
                    transfers = json.loads(send({"action": "read", "path": "transfers.json"})["content"])
                    balances = {row["id"]: row["openingCents"] for row in accounts}
                    for transfer in transfers:
                        balances[transfer["from"]] -= transfer["amountCents"]
                        balances[transfer["to"]] += transfer["amountCents"]
                    outputs = {"balances.json": {"balances": [{"id": name, "balanceCents": balances[name]} for name in sorted(balances)]},
                        "audit.json": {"transferCount": len(transfers), "totalTransferredCents": sum(row["amountCents"] for row in transfers), "netChangeCents": 0}}
                    for name, value in outputs.items():
                        send({"action": "write", "path": name, "content": json.dumps(value, separators=(",", ":"))})
                else:
                    # Independent test oracle is allowed here; it is not
                    # exposed to any actor/learner or claimed as competence.
                    for name, raw in contract._expected:
                        send({"action": "write", "path": name, "content": raw.decode()})
            send({"action": "finish"})
            receipt = attempt.receipt()
        row = {"task": task, "samplingSeed": int(P.proof_sha256([task["contractSha256"], purpose])[:13], 16),
            "attemptPath": path, **receipt}
        return row, decisions

    def fixture(self, *, replay=False):
        state = native_state()
        signature = {"fixedTensors": {}, "tensorInventory": {}, "layers": 1}
        baseline = P._seal({"format": P.BASELINE_FORMAT, "version": P.VERSION, "brainId": "original",
            "parentParameterSha256": sha("parent"), "policySourceSha256": sha("original-policy"),
            "prepared": self.prepared, "signature": signature, "nativeState": state})
        discovery, rewrites, credits = [], [], []
        for index, task in enumerate(self.prepared["trainingTasks"]):
            row, decisions = self.episode(task, success=index == 0)
            discovery.append(row)
            def credit(row, decisions, mode):
                receipt = {key: value for key, value in row.items() if key not in {"task", "samplingSeed", "attemptPath"}}
                active = mode == "verified-replay" or receipt["strictSuccess"]
                return {"mode": mode, "verification": receipt, "turnReturns": [float(receipt["strictSuccess"])] * receipt["turns"],
                    "turnTermCounts": [(1 + bool(value["argumentTokens"])) if active else 0 for value in decisions],
                    "turnSampledDecisionCounts": [1 + len(value["argumentTokens"]) for value in decisions],
                    "decisionEvidence": decisions, "publicOnlyReplay": mode == "verified-replay"}
            credits.append(credit(row, decisions, "reinforce"))
            if row["strictSuccess"]:
                rewrite = {"reviewAccepted": replay, "runbookSha256": sha("private-plan"), "reviewSha256": sha("review"),
                    "publicReplay": True, "privateGuidanceExcludedFromTraining": True}
                if replay:
                    fresh, fresh_decisions = self.episode(task, "rewrite")
                    rewrite["freshExecution"] = fresh
                    credits.append(credit(fresh, fresh_decisions, "verified-replay"))
                rewrites.append(rewrite)
        paths = [row["path"] for row in state["targets"]]
        update = {"applied": True, "sourceSha256": baseline["policySourceSha256"], "beforeSelectedSha256": state["selectedParameterSha256"],
            "afterSelectedSha256": sha("selected-after"), "changed": True, "selectedOwners": state["selectedOwners"],
            "ownerDescriptors": state["selectedOwners"], "terms": sum(sum(row["turnTermCounts"]) for row in credits), "loss": 1.}
        credit = {"format": "omni-native-whole-task-practice-credit-v1", "completed": True,
            "method": "turn-boundary-monte-carlo-and-verified-public-imitation", "critic": False,
            "ordinaryPolicyChanged": False, "newNeuralModules": 0, "featureCoreFrozen": True, "targetPaths": paths,
            "geometryBefore": state["targets"], "geometryAfter": state["targets"], "episodes": credits, "nativeUpdate": update}
        evidence = {"method": P.METHOD, "completed": True, "sameBrain": True, "noCritic": True, "architectureChanged": False,
            "manifestSha256": self.prepared["manifestSha256"], "targetPaths": paths, "sourceParameterSha256": sha("parent"),
            "finalParameterSha256": sha("candidate"), "discovery": discovery, "rewrites": rewrites, "nativeUpdate": update,
            "creditProof": credit, "creditMethod": "turn-boundary-monte-carlo-reinforce", "ordinaryLearningChanged": False,
            "privateGuidanceExcludedFromTraining": True, "originalBrainPublished": False, "improvementEstablished": False}
        training = {"mode": P.METHOD, "steps": 1, "promoted": True, "allRequestedWindowsCompleted": True, "practice": evidence}
        after = copy.deepcopy(state); after["selectedParameterSha256"] = sha("selected-after")
        candidate = SimpleNamespace(resource_policy=self.policy, parameter_checksum=lambda: sha("candidate"))
        return baseline, training, after, signature, candidate

    def seal(self, values):
        baseline, training, state, signature, candidate = values
        with patch.object(P, "_live_state", return_value=state):
            return P.seal_practice_training(candidate, signature, training, baseline, candidate_id="candidate",
                state_checksum=sha("saved"), metadata_sha256=sha("metadata"), evidence_directory=self.directory)

    def verify(self, values, proof):
        baseline, training, *_ = values
        return P.verify_practice_proof_bindings(training, baseline, proof, candidate_id="candidate",
            state_checksum=sha("saved"), metadata_sha256=sha("metadata"), evidence_directory=self.directory, resource_policy=self.policy)

    def test_independent_whole_task_files_native_scope_and_public_replay_bindings(self):
        values = self.fixture(replay=True)
        proof = self.seal(values)
        self.assertTrue(self.verify(values, proof))
        self.assertEqual((proof["verifiedDiscoverySuccesses"], proof["verifiedReplaySuccesses"]), (1, 1))
        self.assertEqual(proof["learningUpdates"], 1)
        self.assertTrue(proof["independentEvaluationRequired"])
        self.assertEqual(proof["format"], "omni-autonomous-practice-proof")
        with patch.object(P, "_live_state", return_value=values[2]):
            self.assertTrue(P.verify_practice_training(values[4], values[3], values[1], values[0], proof,
                candidate_id="candidate", state_checksum=sha("saved"), metadata_sha256=sha("metadata"), evidence_directory=self.directory))

    def test_noop_helper_only_nap_or_critic_cannot_be_practice_completion(self):
        values = self.fixture()
        for kind in ("noop", "helper", "nap", "critic", "architecture", "ordinary", "quality"):
            changed = copy.deepcopy(values[1])
            if kind == "noop": changed["practice"]["nativeUpdate"]["changed"] = False
            if kind == "helper": changed["steps"] = 2
            if kind == "nap": changed["mode"] = "google-sleep-v2"
            if kind == "critic": changed["practice"]["creditProof"]["critic"] = True
            if kind == "architecture": changed["practice"]["architectureChanged"] = True
            if kind == "ordinary": changed["practice"]["ordinaryLearningChanged"] = True
            if kind == "quality": changed["practice"]["improvementEstablished"] = True
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                P._training(changed, values[0], self.directory, self.policy)

    def test_wrong_owners_source_or_native_counts_are_rejected(self):
        values = self.fixture()
        for kind in ("owners", "source", "before", "terms", "returns", "decisions", "masks", "public"):
            changed = copy.deepcopy(values[1]); value = changed["practice"]
            if kind == "owners": value["nativeUpdate"]["selectedOwners"][0]["name"] = "0.ordinary-core"
            if kind == "source": value["nativeUpdate"]["sourceSha256"] = sha("foreign")
            if kind == "before": value["nativeUpdate"]["beforeSelectedSha256"] = sha("foreign")
            if kind == "terms": value["nativeUpdate"]["terms"] += 1
            if kind == "returns": value["creditProof"]["episodes"][-1]["turnReturns"][0] = 1.
            if kind == "decisions": value["creditProof"]["episodes"][0]["turnSampledDecisionCounts"][0] += 1
            if kind == "masks": value["creditProof"]["episodes"][0]["decisionEvidence"][0]["routeMask"] = [0]
            if kind == "public": value["creditProof"]["episodes"][0]["decisionEvidence"][0]["guideTokenCount"] = 1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                P._training(changed, values[0], self.directory, self.policy)

    def test_saved_workspace_tamper_is_rejected_even_when_json_proof_is_unchanged(self):
        values = self.fixture(); proof = self.seal(values)
        receipt = values[1]["practice"]["discovery"][0]
        target = self.directory / receipt["attemptPath"] / "workspace" / "audit.json"
        # A test-local evidence mutation, never a repository/user file.
        target.write_text("{}")
        with self.assertRaises(ValueError): self.verify(values, proof)

    def test_evidence_paths_cannot_escape_or_redirect_to_other_attempts(self):
        values = self.fixture(replay=True)
        for path in ("../workspace", "/tmp/fake", "practice/holdout-" + "f" * 32):
            changed = copy.deepcopy(values[1]); changed["practice"]["discovery"][0]["attemptPath"] = path
            with self.subTest(path=path), self.assertRaises(ValueError): P._training(changed, values[0], self.directory, self.policy)
        changed = copy.deepcopy(values[1]); changed["practice"]["rewrites"][0]["freshExecution"] = changed["practice"]["discovery"][0]
        with self.assertRaises(ValueError): P._training(changed, values[0], self.directory, self.policy)

    def test_live_candidate_not_only_receipt_must_match_selected_and_protected_bytes(self):
        values = self.fixture()
        for field in ("selectedParameterSha256", "protectedParameterSha256", "growth", "modelGraph", "retainedAdditionalMemory"):
            after = copy.deepcopy(values[2])
            after[field] = sha("other") if field.endswith("Sha256") else []
            with self.subTest(field=field), self.assertRaises(ValueError): self.seal((values[0], values[1], after, values[3], values[4]))

    def test_saved_state_metadata_manifest_or_proof_cannot_change(self):
        values = self.fixture(); proof = self.seal(values)
        for field in ("candidateId", "candidateStateSha256", "candidateMetadataSha256", "taskEvidenceSha256", "manifestSha256"):
            changed = copy.deepcopy(proof); changed[field] = "other" if field == "candidateId" else sha("other")
            changed = P._seal({key: value for key, value in changed.items() if key != "sha256"})
            with self.subTest(field=field), self.assertRaises(ValueError): self.verify(values, changed)

    def test_heldout_evaluation_replays_every_distinct_actual_attempt(self):
        episodes = [self.episode(task, "holdout", success=index == 0)[0] for index, task in enumerate(self.prepared["holdoutTasks"])]
        evidence = {"manifestSha256": self.prepared["manifestSha256"], "policySha256": sha("original-policy"),
            "episodes": episodes, "strictSuccesses": 1, "complete": True, "parametersUnchanged": True}
        self.assertTrue(P.verify_practice_evaluation_files(self.prepared, evidence, evidence_directory=self.directory, resource_policy=self.policy))
        wrong = copy.deepcopy(evidence); wrong["strictSuccesses"] += 1
        with self.assertRaises(ValueError): P.verify_practice_evaluation_files(self.prepared, wrong, evidence_directory=self.directory, resource_policy=self.policy)
        with self.assertRaises(InterruptedError): P.verify_practice_evaluation_files(self.prepared, evidence,
            evidence_directory=self.directory, resource_policy=self.policy, cancelled=lambda: True)

    def test_malformed_manifest_nonfinite_credit_and_resource_denial_fail_closed(self):
        values = self.fixture()
        wrong = copy.deepcopy(values[0]); wrong["prepared"]["holdoutTasks"][0] = wrong["prepared"]["trainingTasks"][0]
        with self.assertRaises(ValueError): P._baseline(P._seal({key: value for key, value in wrong.items() if key != "sha256"}))
        changed = copy.deepcopy(values[1]); changed["practice"]["nativeUpdate"]["loss"] = float("nan")
        with self.assertRaises(ValueError): P._training(changed, values[0], self.directory, self.policy)
        self.policy.deny_ram = True
        with self.assertRaisesRegex(RuntimeError, "RAM denied"): P._training(values[1], values[0], self.directory, self.policy)


class ActualNativePracticeStateCases(unittest.TestCase):
    def fixture(self):
        import torch
        from torch import nn
        from omni_core.model import PackedAdaptiveBitLinear, ToolRouteHead, ActionArgumentHead, native_packed_initialization
        from omni_core.brain import AdaptiveBrain
        roots = [nn.Module() for _ in range(6)]
        with native_packed_initialization(torch.Generator().manual_seed(431)):
            route = ToolRouteHead.__new__(ToolRouteHead); nn.Module.__init__(route)
            route.internal_query = PackedAdaptiveBitLinear(2, 2, bias=True)
            route.candidate = PackedAdaptiveBitLinear(2, 2, bias=False)
            route.query = PackedAdaptiveBitLinear(2, 2, bias=True)
            argument = ActionArgumentHead.__new__(ActionArgumentHead); nn.Module.__init__(argument)
            argument.dimensions = 2
            for name in ("condition", "transition", "output"):
                setattr(argument, name, PackedAdaptiveBitLinear(2, 2, bias=True))
            roots[0].tool_route_head, roots[0].action_argument_head = route, argument
            roots[0].core = PackedAdaptiveBitLinear(2, 2, bias=False)
            roots[1].protected = PackedAdaptiveBitLinear(2, 2, bias=False)
        brain = SimpleNamespace(**dict(zip(P._ROOT_NAMES, roots)), resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()),
            _trainable_modules=lambda: tuple(roots), _learned_parameter_tensors=AdaptiveBrain._learned_parameter_tensors)
        return brain

    def signature(self, state):
        tensors = {**state["tensorLayout"], **state["selectedContactPages"]}
        return {"layers": 1, "fixedTensors": tensors, "tensorInventory": dict(tensors)}

    def test_only_actual_existing_decision_heads_are_selected_and_other_heads_protected(self):
        brain = self.fixture(); state = P._live_state(brain)
        self.assertEqual(len(state["targets"]), 5)
        self.assertNotIn("decoder.tool_route_head.query", [row["path"] for row in state["targets"]])
        brain.decoder.tool_route_head.query.parallel_connections.add(0, 0, sign=1, strength=1)
        after = P._live_state(brain)
        self.assertNotEqual(state["protectedParameterSha256"], after["protectedParameterSha256"])
        with self.assertRaises(ValueError): P._unchanged_model(state, after, self.signature(state), self.signature(after))

    def test_selected_native_contacts_may_grow_without_adding_another_neural_module(self):
        brain = self.fixture(); before = P._live_state(brain)
        brain.decoder.tool_route_head.internal_query.parallel_connections.add(0, 0, sign=1, strength=1)
        after = P._live_state(brain)
        self.assertNotEqual(before["selectedParameterSha256"], after["selectedParameterSha256"])
        self.assertEqual(before["protectedParameterSha256"], after["protectedParameterSha256"])
        self.assertTrue(after["selectedContactPages"])
        self.assertTrue(P._unchanged_model(before, after, self.signature(before), self.signature(after)))

    def test_new_modules_or_non_native_selected_buffers_cannot_hide_in_plasticity(self):
        import torch
        from torch import nn
        brain = self.fixture(); before = P._live_state(brain)
        brain.decoder.unrequested = nn.Identity()
        after = P._live_state(brain)
        with self.assertRaises(ValueError): P._unchanged_model(before, after, self.signature(before), self.signature(after))
        brain.decoder.tool_route_head.candidate.register_buffer("fake_strength", torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "representation"): P._live_state(brain)

    def test_baseline_binds_real_selected_bytes_and_separate_manifest_without_a_model_run(self):
        from omni_core import nap_sampling
        from omni_core.brain import AdaptiveBrain
        brain = self.fixture(); state = P._live_state(brain)
        brain.brain_id = "native-component-only"
        brain.parameter_checksum = lambda: AdaptiveBrain._module_parameter_checksum(brain, brain._trainable_modules())
        with patch.object(nap_sampling, "policy_source_identity", return_value=sha("component-policy")):
            result = P.capture_practice_baseline(brain, self.signature(state), prepared())
        self.assertEqual(result["nativeState"]["selectedParameterSha256"], state["selectedParameterSha256"])
        self.assertEqual(result["parentParameterSha256"], brain.parameter_checksum())
        self.assertEqual(result["format"], P.BASELINE_FORMAT)
        self.assertNotIn("nap", result)


from tests.engine import test_basic_learning as _Basic


class BasicPracticeProtectionCases(unittest.TestCase):
    setUpClass = classmethod(_Basic.BasicLearningCases.setUpClass.__func__)
    retire_native = classmethod(_Basic.BasicLearningCases.retire_native.__func__)
    setUp = _Basic.BasicLearningCases.setUp
    retire_scratch = _Basic.BasicLearningCases.retire_scratch
    pager = _Basic.BasicLearningCases.pager
    bind_activity = _Basic.BasicLearningCases.bind_activity
    born = _Basic.BasicLearningCases.born

    def test_genuine_basic_selected_update_retains_unselected_plain_ternary_sources(self):
        import torch
        from omni_core.basic_learning import basic_packed_online_step
        domain = self.born(declarations=(
            _Basic.F.BasicMatrixDeclaration("head", _Basic.BasicOwnerLayout(2, 3), .125),
            _Basic.F.BasicMatrixDeclaration("core", _Basic.BasicOwnerLayout(2, 3), .125)))
        selected, core = domain._owners["head"], domain._owners["core"]
        self.assertEqual(P._protected_subtrees((domain.root,), (selected,)), (core,))
        def digest():
            return P._protected_checksum(SimpleNamespace(), (domain.root,), (selected,), "basic")
        def alter(owner):
            with basic_packed_online_step((domain.root,), learning_rate=1.) as step:
                step.freeze_parameters_except((owner,))
                inputs = torch.ones((2, 3), requires_grad=True)
                output = owner(inputs); loss = output.sum() * 100.; loss.backward()
                inputs.grad = None; output = loss = None
        before = digest()
        alter(selected); self.assertEqual(digest(), before)
        alter(core); self.assertNotEqual(digest(), before)


from tests.engine import test_ultra_native_neural_state as _Ultra


class UltraPracticeProtectionCases(unittest.TestCase):
    setUp = _Ultra.JointNeuralCases.setUp
    cleanup = _Ultra.JointNeuralCases.cleanup
    fixture = _Ultra.JointNeuralCases.fixture
    alter = staticmethod(_Ultra.JointNeuralCases.alter)

    def test_real_ultra_registry_keeps_auxiliary_controls_and_memory_in_protected_digest(self):
        # The host binding alone is inert; its native registered projection,
        # recurrence/control and substrate components are genuine tiny owners.
        proof = importlib.import_module(_Ultra.PACKAGE + ".autonomous_practice_proof")
        host_module = importlib.import_module(_Ultra.PACKAGE + ".ultra_evolution_random")
        updates = importlib.import_module(_Ultra.PACKAGE + ".ultra_connections")
        memory_type = importlib.import_module(_Ultra.PACKAGE + ".ultra_substrate").UltraNeuralSubstrate
        result, _adapter, _store = self.fixture(cortical=True)
        memory = memory_type(16, 19, owner_id="practice-proof-memory", resources=self.ledger.hooks())
        self.addCleanup(memory.close)
        memory.learn("tiny native component")
        selected = result.owners[0]
        actual_host_facade = SimpleNamespace(result=SimpleNamespace(substrate_owners=(memory,)))
        with patch.object(host_module, "actual_native_host", return_value=actual_host_facade):
            def digest():
                return proof._protected_checksum(SimpleNamespace(), (result.module,), (selected,), "ultra")
            before = digest()
            sign = selected.matrix.contact(0, 0).sign
            selected.apply_weight_space_updates((updates.UltraConnectionUpdate(0, 0, sign=-1 if sign != -1 else 1),))
            self.assertEqual(digest(), before)
            control = result.cortical_owners[0]
            with control._learned_phase():
                row = next(iter(next(iter(control.codes.values())).values()))
                row[0] += -1 if row[0] == 26 else 1
            self.assertNotEqual(digest(), before)
            before = digest()
            neuron = next(iter(memory.neuron_vectors))
            memory.neuron_vectors[neuron] = -memory.neuron_vectors[neuron]
            self.assertNotEqual(digest(), before)


from tests.engine import test_autonomous_practice_policy as _Policy


class ProductionPracticeReceiptCases(unittest.TestCase):
    setUp = _Policy.PracticePolicyTests.setUp

    def test_actual_runner_task_policy_and_native_update_receipt_pass_separate_proof(self):
        """Inert feature decoder/controlled choices, real issued native update."""
        from torch import nn
        proof = importlib.import_module(_Policy.PACKAGE + ".autonomous_practice_proof")
        runner = importlib.import_module(_Policy.PACKAGE + ".autonomous_practice")
        brain_module = importlib.import_module(_Policy.PACKAGE + ".brain")
        fence = importlib.import_module(_Policy.PACKAGE + ".unlearning_fence")
        roots = (self.decoder, *(nn.Module() for _ in range(5)))
        for name, root in zip(proof._ROOT_NAMES, roots):
            setattr(self.brain, name, root)
        self.brain._trainable_modules = lambda: roots
        self.brain._learned_parameter_tensors = brain_module.AdaptiveBrain._learned_parameter_tensors
        self.brain.parameter_checksum = lambda: brain_module.AdaptiveBrain._module_parameter_checksum(self.brain, roots)
        self.brain.brain_id = "actual-native-heads-inert-features"
        self.brain.counters = {"training_steps": 0}
        self.brain.config.max_seq_len = 20000
        self.brain.config.learning_rate = 1.
        self.brain.tokenizer = SimpleNamespace(encode=lambda text, add_bos: ([1] if add_bos else []) + list(text.encode()))
        manifest = prepared()
        task = manifest["trainingTasks"][0]
        contract = _Policy.T.create_practice_contract(task["seed"], task["family"])
        inputs = dict(contract._inputs)
        accounts, transfers = json.loads(inputs["accounts.json"]), json.loads(inputs["transfers.json"])
        balances = {row["id"]: row["openingCents"] for row in accounts}
        for transfer in transfers:
            balances[transfer["from"]] -= transfer["amountCents"]
            balances[transfer["to"]] += transfer["amountCents"]
        outputs = {"balances.json": {"balances": [{"id": name, "balanceCents": balances[name]} for name in sorted(balances)]},
            "audit.json": {"transferCount": len(transfers), "totalTransferredCents": sum(row["amountCents"] for row in transfers), "netChangeCents": 0}}
        actions = [{"action": "read", "path": "accounts.json"}, {"action": "read", "path": "transfers.json"},
            *({"action": "write", "path": name, "content": json.dumps(value, separators=(",", ":"))} for name, value in outputs.items()),
            {"action": "finish"}, *({"action": "finish"} for _task in manifest["trainingTasks"][1:])]
        routes = _Policy.T.practice_routes(contract)
        indices = {row["action"]: index + 1 for index, row in enumerate(routes)}
        choices = []
        for action in actions:
            route = 0 if action["action"] == "finish" else indices[action["action"]]
            choices.append(route)
            if route:
                arguments = {key: value for key, value in action.items() if key != "action"}
                choices.extend(_Policy.P._json(arguments).encode()); choices.append(256)
        pending = iter(choices)
        def controlled_sample(logits, mask, temperature, _generator):
            token = next(pending)
            self.assertIn(token, mask)
            return token, float(_Policy.P._log_probability(logits, token, mask, temperature).detach())
        def signature():
            state = proof._live_state(self.brain)
            tensors = {**state["tensorLayout"], **state["selectedContactPages"]}
            return {"fixedTensors": tensors, "tensorInventory": dict(tensors), "layers": 0}
        old_signature = signature()
        baseline = proof.capture_practice_baseline(self.brain, old_signature, manifest)
        rejected_review = ("inert reviewed plan", {"reviewAccepted": False, "runbookSha256": sha("plan"),
            "reviewSha256": sha("reject"), "publicReplay": True, "privateGuidanceExcludedFromTraining": True})
        with patch.object(fence, "require_brain_source_fence"), patch.object(fence, "reject_source"), \
                patch.object(_Policy.P, "_sample", side_effect=controlled_sample), patch.object(runner, "_runbook", return_value=rejected_review):
            training = runner.run_practice(self.brain, self.temp.name, manifest)
        self.assertIsNone(next(pending, None))
        self.assertTrue(training["practice"]["nativeUpdate"]["changed"])
        self.assertEqual(training["practice"]["nativeUpdate"]["terms"], 9)
        current_signature = signature()
        sealed = proof.seal_practice_training(self.brain, current_signature, training, baseline, candidate_id="native-fixture",
            state_checksum=sha("inert-save-binding"), metadata_sha256=sha("inert-metadata-binding"), evidence_directory=self.temp.name)
        self.assertTrue(proof.verify_practice_proof_bindings(training, baseline, sealed, candidate_id="native-fixture",
            state_checksum=sha("inert-save-binding"), metadata_sha256=sha("inert-metadata-binding"), evidence_directory=self.temp.name,
            resource_policy=self.policy))
        self.assertEqual(sealed["verifiedDiscoverySuccesses"], 1)
        self.assertEqual(sealed["verifiedReplaySuccesses"], 0)
        changed = copy.deepcopy(training); changed["practice"]["nativeUpdate"]["selectedOwners"][0]["name"] = "0.decoder.core"
        with self.assertRaises(ValueError):
            proof.verify_practice_proof_bindings(changed, baseline, sealed, candidate_id="native-fixture",
                state_checksum=sha("inert-save-binding"), metadata_sha256=sha("inert-metadata-binding"), evidence_directory=self.temp.name,
                resource_policy=self.policy)


if __name__ == "__main__":
    unittest.main()
