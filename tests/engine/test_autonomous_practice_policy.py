"""Practice-policy component checks; no real brain construction or training.

The decoder below is an inert feature facade. Selected decision projections
are real tiny native operators. Controlled sample choices test protocol paths,
not learned competence, trained-task success or full-brain integration.
"""
from contextlib import contextmanager
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import torch
from torch import nn

PACKAGE = "_omni_practice_policy_components"
if PACKAGE not in sys.modules:
    package = ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
P = importlib.import_module(PACKAGE + ".autonomous_practice_policy")
T = importlib.import_module(PACKAGE + ".autonomous_practice_tasks")
M = importlib.import_module(PACKAGE + ".model")
NS = importlib.import_module(PACKAGE + ".nap_sampling")
GenerationMetadataOwner = importlib.import_module(PACKAGE + ".generation_invocation").GenerationMetadataOwner
Q = importlib.import_module(PACKAGE + ".shared_resource_ledger")


class Policy:
    """Synthetic operator residency, actual owned-file quota accounting."""
    def __init__(self, directory):
        self.ledger = Q.SharedResourceLedger(Path(directory) / "quota.sqlite3")
        self.ledger.register_owner("practice-policy-component", 128 * 1024 ** 2, 64 * 1024 ** 2)

    def reserve_ram(self, count, purpose):
        return self.ledger.reserve("practice-policy-component", "ram", count,
            ram_budget_bytes=128 * 1024 ** 2, observed_ram_bytes=0, verified=True)

    def reserve_spill(self, count, purpose):
        return self.ledger.reserve("practice-policy-component", "spill", count)

    @property
    def held(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0]


def component_source_identity(brain):
    rows = [(name, id(value), value._version) for name, value in brain.decoder.named_buffers()]
    for name, value in brain.decoder.named_modules():
        if type(value).__name__ == "UltraTorchMatrixOwner":
            rows.append((name, value.generation_signature()))
        elif type(value).__name__ == "BasicPackedOwner":
            rows.append((name, id(value._canonical_state), value.mutation_epoch))
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def standard_checksum(root):
    result = hashlib.sha256()
    for name, module in root.named_modules():
        if type(module) is M.PackedAdaptiveBitLinear:
            result.update(name.encode())
            for value in module.authoritative_packed_tensors():
                result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


EMPTY = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
ROUTES = (
    {"toolId": "practice.workspace", "action": "inspect", "inputSchema": EMPTY},
    {"toolId": "practice.workspace", "action": "write", "inputSchema": {
        "type": "object", "properties": {"path": {"type": "string", "enum": ["result.json"]},
                                           "content": {"type": "string"}},
        "required": ["path", "content"], "additionalProperties": False}},
)


class Decoder(GenerationMetadataOwner, nn.Module):
    """No transformer/brain: fixed token-derived activity plus native heads."""
    def __init__(self):
        nn.Module.__init__(self)
        self.inputs = []
        with M.native_packed_initialization(torch.Generator().manual_seed(129)):
            self.core = M.PackedAdaptiveBitLinear(2, 2, bias=False)
            route = M.ToolRouteHead.__new__(M.ToolRouteHead)
            nn.Module.__init__(route)
            route.internal_query = M.PackedAdaptiveBitLinear(2, 2, bias=True)
            route.candidate = M.PackedAdaptiveBitLinear(1024, 2, bias=False)
            route.query = M.PackedAdaptiveBitLinear(1024, 2, bias=True)
            route.register_buffer("null_features", M.ToolRouteHead.encode("<no-action>"))
            route.register_buffer("route_features", torch.empty(0, 1024))
            route.register_buffer("route_keys", torch.empty((0, 32), dtype=torch.uint8))
            route.register_buffer("experience_event_keys", torch.empty((0, 32), dtype=torch.uint8))
            for name in ("training_steps", "internal_training_steps", "experience_updates"):
                route.register_buffer(name, torch.tensor(0))
            self.tool_route_head = route
            argument = M.ActionArgumentHead.__new__(M.ActionArgumentHead)
            nn.Module.__init__(argument)
            argument.dimensions = 2
            argument.condition = M.PackedAdaptiveBitLinear(1026, 2, bias=True)
            # Frozen lookup is an inert fixture; no learned embedding update is
            # exercised or claimed by these decision-projection checks.
            argument.token_embedding = nn.Embedding(258, 2)
            argument.transition = M.PackedAdaptiveBitLinear(4, 2, bias=True)
            argument.output = M.PackedAdaptiveBitLinear(2, 257, bias=True)
            argument.register_buffer("route_keys", torch.empty((0, 32), dtype=torch.uint8))
            argument.register_buffer("grounded_route_updates", torch.empty((0,), dtype=torch.long))
            argument.register_buffer("training_steps", torch.tensor(0))
            argument.register_buffer("grounded_steps", torch.tensor(0))
            self.action_argument_head = argument

    def _generation_signature(self, _bias, *, learned_only=False):
        return tuple((name, id(value), value._version) for name, value in self.named_buffers())

    def forward(self, ids):
        self.inputs.append(tuple(ids[0].tolist()))
        # Fixed public versus guided feature differences, not real cognition.
        raw = torch.stack((ids.float() / 259., torch.ones_like(ids).float()), -1)
        return {"hidden": torch.tanh(self.core(raw))}


class PracticePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.policy = Policy(self.temp.name)
        self.decoder = Decoder()
        self.brain = SimpleNamespace(decoder=self.decoder, device=torch.device("cpu"),
            config=SimpleNamespace(max_seq_len=2048, vocab_size=259),
            resource_policy=self.policy, _live_paging_cache_directory=self.temp.name,
            _trainable_modules=lambda: (self.decoder,), parameter_checksum=lambda: standard_checksum(self.decoder))
        self.addCleanup(lambda: self.assertEqual(self.policy.held, 0))
        for module in (P, NS):
            mocked = patch.object(module, "policy_source_identity", side_effect=component_source_identity)
            mocked.start(); self.addCleanup(mocked.stop)

    def session(self, **kwargs):
        result = P.PracticePolicySession(self.brain, ROUTES, seed=7, **kwargs)
        self.addCleanup(result.close)
        return result

    def choose(self, session, route, arguments=None, *, turn="one", public=(1, 65), guide=()):
        choices = [route]
        if route:
            choices += list(P._json(arguments or {}).encode("utf-8")) + [256]
        remaining = iter(choices)
        def sample(logits, mask, temperature, _generator):
            token = next(remaining)
            self.assertIn(token, mask)
            return token, float(P._log_probability(logits, token, mask, temperature).detach())
        with patch.object(P, "_sample", side_effect=sample):
            result = session.sample(public, turn_id=turn, guide_tokens=guide)
        self.assertIsNone(next(remaining, None))
        return result

    def proof(self, session, success=True):
        # Explicit inert verifier seam for learner arithmetic/operator tests.
        # Real proof admission is exercised separately below.
        marker = object()
        evidence = {"policySha256": session.policy_sha256,
            "decisionSha256s": [item.evidence()["decisionSha256"] for item in session.dispatched],
            "strictSuccess": success, "terminalReason": "finished"}
        def require(value):
            if value is not marker:
                raise ValueError("not this inert verifier result")
            return copy.deepcopy(evidence)
        return marker, require

    def test_sampler_uses_existing_heads_exact_masks_and_separate_public_state(self):
        session = self.session()
        result = self.choose(session, 2, {"path": "result.json", "content": 'hello\n"world" ☃'}, guide=(90, 91))
        self.assertEqual(result.action, {"action": "write", "path": "result.json", "content": 'hello\n"world" ☃'})
        evidence = result.evidence()
        self.assertEqual(self.decoder.inputs, [(1, 65, 90, 91), (1, 65)])
        self.assertEqual(evidence["publicTokens"], [1, 65])
        self.assertEqual(evidence["guideTokenCount"], 2)
        self.assertNotEqual(evidence["featureSha256"], evidence["publicFeatureSha256"])
        self.assertEqual(evidence["argumentTokens"][-1], 256)
        self.assertTrue(all(token in mask for token, mask in zip(evidence["argumentTokens"], evidence["argumentMasks"])))
        self.assertFalse(any("guideTokens" == key for key in evidence))
        self.assertEqual(session.validate_decision(result, result.action)["decisionSha256"], evidence["decisionSha256"])

    def test_deterministic_private_rng_preserves_global_rng_and_source(self):
        first, second = self.session(), self.session()
        before = self.brain.parameter_checksum()
        rng = torch.get_rng_state().clone()
        left = first.sample((1, 65), turn_id="one")
        right = second.sample((1, 65), turn_id="one")
        self.assertEqual(left.action, right.action)
        self.assertEqual(left.evidence(), right.evidence())
        self.assertEqual(self.brain.parameter_checksum(), before)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_budget_exhaustion_is_an_actual_invalid_decision_not_silently_dropped(self):
        session = self.session(max_argument_bytes=1)
        choices = iter((2, 123))
        with patch.object(P, "_sample", side_effect=lambda logits, mask, temperature, rng:
                (lambda token: (token, float(P._log_probability(logits, token, mask, temperature))))(next(choices))):
            result = session.sample((1, 65), turn_id="one")
        self.assertFalse(result.valid)
        self.assertEqual(result.action, {"action": "invalid", "reason": "argument-budget"})
        self.assertEqual(result.evidence()["argumentTokens"], [123])
        session.validate_decision(result, result.action)

    def test_changed_action_replay_duplicate_foreign_and_out_of_order_are_refused(self):
        session = self.session()
        first, second = self.choose(session, 0), self.choose(session, 0, turn="two")
        with self.assertRaisesRegex(ValueError, "next actual"):
            session.validate_decision(second, second.action)
        with self.assertRaisesRegex(ValueError, "differs"):
            session.validate_decision(first, {"action": "inspect"})
        session.validate_decision(first, first.action)
        with self.assertRaisesRegex(ValueError, "next actual"):
            session.validate_decision(first, first.action)
        with self.assertRaises(TypeError):
            P.PracticeDecision(object())
        with self.assertRaises(ValueError):
            session.validate_decision(object(), {"action": "finish"})

    def test_changed_native_policy_or_retained_features_refuse_learning(self):
        session = self.session()
        decision = self.choose(session, 0)
        _, _, state, _, _ = P._DECISIONS[decision]
        state.add_(1)
        with self.assertRaisesRegex(ValueError, "conditioning"):
            decision.evidence()
        session.close()
        current = self.session()
        self.choose(current, 0)
        self.decoder.tool_route_head.internal_query.fill_ternary_(1)
        with self.assertRaisesRegex(ValueError, "unchanged sampled policy"):
            current.sample((1, 65), turn_id="two")

    def test_public_context_overflow_stops_before_inert_forward_without_truncating(self):
        session = self.session()
        with self.assertRaisesRegex(ValueError, "without truncation"):
            session.sample((1,) * 2049, turn_id="one")
        self.assertEqual(self.decoder.inputs, [])

    def test_turn_return_credit_does_not_decay_inside_a_turn(self):
        self.assertEqual(P._returns(3, 1., .5), (.25, .5, 1.))
        self.assertEqual(P._returns(3, 1., 1.), (1., 1., 1.))
        self.assertEqual(P._returns(3, 0., .9), (0., 0., 0.))
        for bad in (-.1, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                P._returns(2, 1., bad)

    def test_real_task_failed_finish_is_bound_and_never_enters_native_writer(self):
        contract = T.create_practice_contract(11)
        routes = tuple(route for route in T.practice_routes(contract) if route["action"] != "finish")
        with P.PracticePolicySession(self.brain, routes, seed=2) as session:
            with T.PracticeAttempt(Path(self.temp.name) / "failure", contract, self.policy,
                    policy_identity=session.policy_sha256, decision_validator=session.validate_decision) as attempt:
                decision = self.choose(session, 0)
                attempt.execute(decision.action, decision=decision)
                verification = attempt.verification()
                session.finish(verification)
                with patch.object(P, "nap_gradient_step", side_effect=AssertionError("failed task cannot touch native plasticity")):
                    result = P.learn_practice_episodes(((session, verification, "reinforce"),), learning_rate=1.)
                self.assertFalse(result["nativeUpdate"]["applied"])
                self.assertFalse(result["completed"])
                self.assertEqual(result["reason"], "no-verified-successful-episode")

    def test_plain_dict_and_foreign_verification_do_not_authorize_learning(self):
        session = self.session()
        decision = self.choose(session, 0)
        session.validate_decision(decision, decision.action)
        with self.assertRaisesRegex(ValueError, "issued independent"):
            session.finish({"strictSuccess": True})
        marker, require = self.proof(session)
        with patch.object(T, "require_verification", side_effect=require):
            with self.assertRaises(ValueError):
                session.finish(object())

    def test_verified_public_replay_native_step_never_updates_feature_core(self):
        session = self.session()
        decision = self.choose(session, 2, {"path": "result.json", "content": "ok"}, guide=(90, 91))
        session.validate_decision(decision, decision.action)
        marker, require = self.proof(session)
        before = tuple(value.clone() for value in self.decoder.core.authoritative_packed_tensors())
        modules = tuple((name, id(module)) for name, module in self.decoder.named_modules())
        with patch.object(T, "require_verification", side_effect=require):
            result = P.learn_practice_episodes(((session, marker, "verified-replay"),), learning_rate=10.)
        self.assertTrue(result["nativeUpdate"]["applied"])
        self.assertGreater(result["nativeUpdate"]["terms"], 1)
        self.assertEqual(result["geometryBefore"], result["geometryAfter"])
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(before, self.decoder.core.authoritative_packed_tensors())))
        self.assertEqual(tuple((name, id(module)) for name, module in self.decoder.named_modules()), modules)
        self.assertEqual(result["targetPaths"], sorted(result["targetPaths"]))
        self.assertTrue(all("action_argument_head" in path or "tool_route_head" in path for path in result["targetPaths"]))
        self.assertFalse(any("token_embedding" in path or "tool_route_head.query" in path for path in result["targetPaths"]))
        with self.assertRaisesRegex(ValueError, "consumed"):
            session.sample((1, 65), turn_id="again")

    def test_guided_replay_recomputes_public_logits_not_guided_logits(self):
        session = self.session()
        decision = self.choose(session, 0, public=(1, 65), guide=(7, 8, 9))
        session.validate_decision(decision, decision.action)
        marker, require = self.proof(session)
        _, _, guided, public, _ = P._DECISIONS[decision]
        expected = -P._log_probability(session.route_head.forward_internal(public, session.features)[0], 0, (0, 1, 2), 1.)
        guided_loss = -P._log_probability(session.route_head.forward_internal(guided, session.features)[0], 0, (0, 1, 2), 1.)
        captured = []
        @contextmanager
        def capture(_brain, _targets, loss, **options):
            values = list(loss()); captured.extend(float(value.detach()) for value in values)
            yield SimpleNamespace(applied=True, source_sha256=session.policy_sha256,
                before_selected_sha256="a" * 64, after_selected_sha256="b" * 64, changed=True,
                selected_owners=(), terms=len(values), loss=sum(captured))
        with patch.object(T, "require_verification", side_effect=require), patch.object(P, "nap_gradient_step", side_effect=capture):
            P.learn_practice_episodes(((session, marker, "verified-replay"),), learning_rate=1.)
        self.assertAlmostEqual(captured[0], float(expected.detach()), places=6)
        # The assertion compares feature provenance, not task intelligence.
        self.assertFalse(torch.equal(guided, public))

    def test_schema_masks_reject_unsupported_optional_fields_and_escaped_path_attack(self):
        bad = copy.deepcopy(ROUTES[1]["inputSchema"])
        bad["required"] = ["path"]
        with self.assertRaisesRegex(ValueError, "every field required"):
            P._ArgumentGrammar(bad)
        grammar = P._ArgumentGrammar({"type": "object", "properties": {"path": {"type": "string", "enum": ["safe.json"]}},
            "required": ["path"], "additionalProperties": False})
        for value in b'{"path":"':
            grammar.accept(value)
        self.assertEqual(grammar.allowed(), (ord("s"),))
        with self.assertRaises(ValueError):
            grammar.accept(ord("."))

    def test_json_grammar_preserves_unicode_and_escaped_content(self):
        grammar = P._ArgumentGrammar(ROUTES[1]["inputSchema"])
        content = {"path": "result.json", "content": "emoji 🧠\\\t\nquote\""}
        for token in P._json(content).encode("utf-8"):
            self.assertIn(token, grammar.allowed())
            grammar.accept(token)
        self.assertTrue(grammar.complete)
        self.assertEqual(grammar.allowed(), (256,))
        grammar.accept(256)

    def test_planning_and_file_actions_receive_real_verified_whole_task_credit(self):
        contract = T.create_practice_contract(22)
        routes = T.practice_routes(contract)
        by_name = {row["action"]: index + 1 for index, row in enumerate(routes)}
        with P.PracticePolicySession(self.brain, routes, seed=14, max_argument_bytes=2048) as session:
            with T.PracticeAttempt(Path(self.temp.name) / "success", contract, self.policy,
                    policy_identity=session.policy_sha256, decision_validator=session.validate_decision) as attempt:
                def execute(name, arguments=None):
                    index = 0 if name == "finish" else by_name[name]
                    decision = self.choose(session, index, arguments, turn=str(len(session.decisions)))
                    return attempt.execute(decision.action, decision=decision)
                execute("plan", {"content": "Read both sources, reconcile every transfer, then write both outputs."})
                accounts = json.loads(execute("read", {"path": "accounts.json"})["content"])
                transfers = json.loads(execute("read", {"path": "transfers.json"})["content"])
                balances = {row["id"]: row["openingCents"] for row in accounts}
                for transfer in transfers:
                    balances[transfer["from"]] -= transfer["amountCents"]
                    balances[transfer["to"]] += transfer["amountCents"]
                execute("write", {"path": "balances.json", "content": json.dumps({"balances": [
                    {"id": key, "balanceCents": balances[key]} for key in sorted(balances)]})})
                execute("write", {"path": "audit.json", "content": json.dumps({"transferCount": len(transfers),
                    "totalTransferredCents": sum(row["amountCents"] for row in transfers), "netChangeCents": 0})})
                execute("finish")
                proof = attempt.verification()
                self.assertTrue(proof.evidence()["strictSuccess"])
                before = tuple(value.clone() for value in self.decoder.core.authoritative_packed_tensors())
                result = P.learn_practice_episodes(((session, proof, "reinforce"),), learning_rate=10., gamma_turn=.9)
                self.assertTrue(result["nativeUpdate"]["applied"])
                self.assertEqual(len(result["episodes"][0]["turnReturns"]), 6)
                self.assertAlmostEqual(result["episodes"][0]["turnReturns"][0], .9 ** 5)
                self.assertEqual(result["episodes"][0]["turnReturns"][-1], 1.)
                self.assertTrue(all(torch.equal(left, right) for left, right in zip(before, self.decoder.core.authoritative_packed_tensors())))
                proof_module = importlib.import_module(PACKAGE + ".autonomous_practice_proof")
                episode = result["episodes"][0]
                task = {"family": contract.family, "seed": contract.seed, "contractSha256": contract.digest}
                derived_terms = []
                for index, record in enumerate(episode["decisionEvidence"]):
                    scalar_count, sampled_count = proof_module._decision_terms(record, index, proof.evidence(),
                        task, "reinforce", episode["turnReturns"][index],
                        {"temperature": 1., "maxArgumentBytes": 2048})
                    self.assertEqual(scalar_count, episode["turnTermCounts"][index])
                    self.assertEqual(sampled_count, episode["turnSampledDecisionCounts"][index])
                    derived_terms.append(scalar_count)
                self.assertEqual(sum(derived_terms), result["nativeUpdate"]["terms"])

    def test_ultra_existing_native_decision_projections_commit_without_core_changes(self):
        U = importlib.import_module(PACKAGE + ".ultra_torch")
        C = importlib.import_module(PACKAGE + ".ultra_connections")
        temporal = importlib.import_module(PACKAGE + ".ultra_temporal")
        owners = []
        for path, prior in tuple(self.decoder.named_modules()):
            if type(prior) is not M.PackedAdaptiveBitLinear:
                continue
            count = prior.out_features * prior.in_features
            signs = [1 if (index % 3) else -1 for index in range(count)]
            matrix = C.UltraConnectionMatrix.from_values(prior.out_features, prior.in_features, signs, [4] * count)
            bias = C.UltraConnectionMatrix.from_values(1, prior.out_features, [1] * prior.out_features,
                [2] * prior.out_features) if prior.has_bias else None
            owner = U.UltraTorchMatrixOwner(path, matrix, bias=bias, scale=.125, learning_rate=1.,
                resources=temporal.ResourceHooks(lambda count, purpose: self.policy.reserve_ram(count, purpose),
                    lambda lease: lease.release()))
            owners.append(owner)
            container, _, key = path.rpartition(".")
            parent = self.decoder.get_submodule(container) if container else self.decoder
            setattr(parent, key, U.UltraPackedLinear(owner))
        matrix = C.UltraConnectionMatrix.from_values(258, 2, [1, -1] * 258, [2] * 516)
        embedding_owner = U.UltraTorchMatrixOwner("argument-token-embedding", matrix, scale=.125, learning_rate=1.,
            resources=temporal.ResourceHooks(lambda count, purpose: self.policy.reserve_ram(count, purpose),
                lambda lease: lease.release()))
        owners.append(embedding_owner)
        self.decoder.action_argument_head.token_embedding = U.UltraPackedEmbedding(embedding_owner)
        self.decoder.__dict__["_ultra_native_owner_registry"] = tuple(owners)
        def close():
            import gc
            gc.collect()
            for owner in reversed(owners):
                owner.close()
        self.addCleanup(close)
        session = self.session()
        decision = self.choose(session, 2, {"path": "result.json", "content": "ok"})
        session.validate_decision(decision, decision.action)
        marker, require = self.proof(session)
        before = self.decoder.core.owner.get_extra_state()
        with patch.object(T, "require_verification", side_effect=require):
            result = P.learn_practice_episodes(((session, marker, "reinforce"),), learning_rate=1.)
        self.assertTrue(result["nativeUpdate"]["applied"])
        self.assertTrue(all(row["family"] == "ultra" for row in result["nativeUpdate"]["selectedOwners"]))
        self.assertEqual(self.decoder.core.owner.get_extra_state(), before)
        self.assertEqual(result["geometryBefore"], result["geometryAfter"])

    def test_connected_heads_resolve_original_owners_and_keep_bridges_frozen(self):
        connected = importlib.import_module(PACKAGE + ".connected_regions")
        class JoinedFacade(GenerationMetadataOwner, nn.Module):
            def __init__(self):
                nn.Module.__init__(self)
                self.regions = nn.ModuleList()
                for _ in range(2):
                    region = nn.Module(); region.decoder = Decoder(); self.regions.append(region)
                with M.native_packed_initialization(torch.Generator().manual_seed(12)):
                    self.tool_route_head = connected.ConnectedToolRouteHead(self.regions, (2, 2))
                    self.action_argument_head = connected.ConnectedArgumentHead(self.regions, (2, 2))
            def _generation_signature(self, _bias, *, learned_only=False):
                return tuple((name, id(value), value._version) for name, value in self.named_buffers())
            def forward(self, ids):
                return {"hidden": torch.cat([region.decoder(ids)["hidden"] for region in self.regions], -1)}
        # Constructors are only the existing heads/bridge operators; the
        # joined decoder itself is an inert facade, not ConnectedOmniDecoder.
        self.decoder = JoinedFacade()
        self.brain.decoder = self.decoder
        self.brain._trainable_modules = lambda: (self.decoder,)
        session = self.session()
        decision = self.choose(session, 2, {"path": "result.json", "content": "ok"})
        session.validate_decision(decision, decision.action)
        marker, require = self.proof(session)
        bridges = self.decoder.action_argument_head.transition.exchange
        before = standard_checksum(bridges)
        with patch.object(T, "require_verification", side_effect=require):
            result = P.learn_practice_episodes(((session, marker, "reinforce"),), learning_rate=10.)
        self.assertEqual(len(result["targetPaths"]), 10)
        self.assertTrue(all(path.startswith("decoder.regions.") for path in result["targetPaths"]))
        self.assertEqual(standard_checksum(bridges), before)
        self.assertTrue(result["nativeUpdate"]["applied"])

    def test_basic_real_plain_domain_decision_owners_commit_without_core_changes(self):
        """Real Basic operators/transaction; no Basic brain factory or decoder."""
        import importlib.util
        import shutil
        F = importlib.import_module(PACKAGE + ".basic_native_factory")
        layout = importlib.import_module(PACKAGE + ".basic_ternary_layout")
        O = importlib.import_module(PACKAGE + ".offload")
        paging = importlib.import_module(PACKAGE + ".native_core_paging")
        working = importlib.import_module(PACKAGE + ".working_attention_paging")
        directory = Path(self.temp.name) / "basic"
        directory.mkdir()
        spec = importlib.util.spec_from_file_location("practice_policy_basic_component_builder",
            Path(__file__).resolve().parents[2] / "scripts" / "build-basic-native-kernels.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        builder.build(directory / "kernels")
        ledger = Q.SharedResourceLedger(directory / "quota.sqlite3")
        policy = O.ResourcePolicy(directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="practice-basic-component", shared_storage_pool_bytes=32 * O.MIB,
            shared_ledger=ledger, execution_device="cpu")
        if shutil.disk_usage(directory).free < O.GIB + 32 * O.MIB:
            self.skipTest("actual disk cannot admit the bounded Basic operator fixture")
        pager = paging.NativeCorePager(directory / "weights", resource_policy=policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        activity = working.WorkingAttentionPager(directory / "activity", resident_budget_bytes=4 * O.MIB,
            scratch_budget_bytes=4 * O.MIB, device_tile_budget_bytes=O.MIB, resource_policy=policy,
            page_tokens=8, compute_device="cpu")
        declaration_specs = [(path, node.out_features, node.in_features, node.has_bias)
            for path, node in self.decoder.named_modules() if type(node) is M.PackedAdaptiveBitLinear]
        declarations = tuple(F.BasicMatrixDeclaration(path, layout.BasicOwnerLayout(rows, columns, bias), .125)
            for path, rows, columns, bias in declaration_specs)
        domain = F.BasicNativeDomain.component(policy, pager, declarations, seed=9187, kernel_directory=directory / "kernels")
        domain.bind_working_pager(activity)
        self.addCleanup(pager.close)
        self.addCleanup(activity.close)
        def close_domain():
            import gc
            gc.collect()
            domain.close()
        self.addCleanup(close_domain)
        for path, _rows, _columns, _bias in declaration_specs:
            parent_path, _, key = path.rpartition(".")
            parent = self.decoder.get_submodule(parent_path) if parent_path else self.decoder
            setattr(parent, key, domain._owners[path])
        self.decoder.action_argument_head.token_embedding.weight.requires_grad_(False)
        self.brain.resource_policy = policy
        self.brain._live_paging_cache_directory = directory
        self.brain._trainable_modules = lambda: (domain.root,)
        session = self.session()
        decision = self.choose(session, 2, {"path": "result.json", "content": "ok"})
        session.validate_decision(decision, decision.action)
        marker, require = self.proof(session)
        before = domain._owners["core"]._digests()
        with patch.object(T, "require_verification", side_effect=require):
            result = P.learn_practice_episodes(((session, marker, "reinforce"),), learning_rate=1.)
        self.assertTrue(result["nativeUpdate"]["applied"])
        self.assertTrue(all(row["family"] == "basic" for row in result["nativeUpdate"]["selectedOwners"]))
        self.assertEqual(domain._owners["core"]._digests(), before)
        self.assertEqual(result["geometryBefore"], result["geometryAfter"])


if __name__ == "__main__":
    unittest.main()
