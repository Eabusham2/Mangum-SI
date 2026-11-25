"""Real private filesystem tasks/verifiers; no brain, model, or shell execution."""
import csv
from dataclasses import replace
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest


PACKAGE = "_omni_autonomous_practice_tasks_components"
if PACKAGE not in sys.modules:
    package = ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
    sys.modules[PACKAGE] = package
M = importlib.import_module(PACKAGE + ".autonomous_practice_tasks")
Q = importlib.import_module(PACKAGE + ".shared_resource_ledger")


class Policy:
    """Synthetic measured residency with the real owned-file quota ledger."""
    def __init__(self, root):
        self.ledger = Q.SharedResourceLedger(root / "quota.sqlite3")
        self.ledger.register_owner("practice-component", 64 * 1024 ** 2, 64 * 1024 ** 2)
        self.deny_ram = self.deny_disk = False

    def reserve_ram(self, count, purpose):
        if self.deny_ram:
            raise RuntimeError("selected RAM denied")
        return self.ledger.reserve("practice-component", "ram", count,
            ram_budget_bytes=64 * 1024 ** 2, observed_ram_bytes=0, verified=True)

    def reserve_spill(self, count, purpose):
        if self.deny_disk:
            raise RuntimeError("selected disk denied")
        return self.ledger.reserve("practice-component", "spill", count)


class PracticeTaskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.policy = Policy(self.root)
        self.next_attempt = 0

    def attempt(self, contract=None, **kwargs):
        self.next_attempt += 1
        return M.PracticeAttempt(self.root / ("attempt-%d" % self.next_attempt),
            contract or M.create_practice_contract(71), self.policy, **kwargs)

    @staticmethod
    def solve_ledger(attempt):
        # Independent test-side solution using only the actor's real interface.
        accounts = json.loads(attempt.execute({"action": "read", "path": "accounts.json"})["content"])
        transfers = json.loads(attempt.execute({"action": "read", "path": "transfers.json"})["content"])
        balances = {row["id"]: row["openingCents"] for row in accounts}
        for transfer in transfers:
            balances[transfer["from"]] -= transfer["amountCents"]
            balances[transfer["to"]] += transfer["amountCents"]
        for name, value in (("balances.json", {"balances": [{"id": key, "balanceCents": balances[key]} for key in sorted(balances)]}),
                            ("audit.json", {"transferCount": len(transfers), "totalTransferredCents": sum(row["amountCents"] for row in transfers), "netChangeCents": 0})):
            attempt.execute({"action": "write", "path": name, "content": json.dumps(value, indent=2)})

    @staticmethod
    def solve_csv(attempt):
        catalog = attempt.execute({"action": "read", "path": "catalog.csv"})["content"]
        orders = attempt.execute({"action": "read", "path": "orders.csv"})["content"]
        prices = {row["product_id"]: int(row["unit_cents"]) for row in csv.DictReader(io.StringIO(catalog))}
        all_rows = list(csv.DictReader(io.StringIO(orders)))
        last = {row["order_id"]: row for row in all_rows}
        active = [row for row in last.values() if row["status"] == "active"]
        quantities = {key: sum(int(row["quantity"]) for row in active if row["product_id"] == key) for key in prices}
        csv_out = io.StringIO(newline="")
        writer = csv.writer(csv_out, lineterminator="\n")
        writer.writerow(["product_id", "quantity", "total_cents"])
        writer.writerows((key, quantities[key], quantities[key] * prices[key]) for key in sorted(prices))
        attempt.execute({"action": "write", "path": "totals.csv", "content": csv_out.getvalue()})
        summary = {"activeOrders": len(active), "units": sum(quantities.values()),
                   "revenueCents": sum(quantities[key] * prices[key] for key in prices),
                   "discardedRows": len(all_rows) - len(active)}
        attempt.execute({"action": "write", "path": "summary.json", "content": json.dumps(summary)})

    def test_contract_determinism_independent_seed_and_no_expected_public_fields(self):
        for family in M.PRACTICE_FAMILIES:
            contract = M.create_practice_contract(71, family)
            self.assertEqual(contract, M.create_practice_contract(71, family))
            self.assertEqual(contract, M.restore_practice_contract(contract.manifest()))
            self.assertNotEqual(contract.fixture_sha256, M.create_practice_contract(72, family).fixture_sha256)
            self.assertEqual(contract.public()["maxTurns"], 24)
            self.assertNotIn("seed", contract.public())
            self.assertNotIn("expected", json.dumps(contract.public()).lower())
            modified = contract.manifest(); modified["maxTurns"] += 1
            with self.assertRaises(ValueError): M.restore_practice_contract(modified)

    def test_forged_hidden_contract_cannot_create_attempt(self):
        contract = M.create_practice_contract(71)
        with self.assertRaisesRegex(ValueError, "modified"):
            self.attempt(replace(contract, _expected=(("audit.json", b"{}"),)))

    def test_action_schemas_have_only_private_workspace_paths(self):
        contract = M.create_practice_contract(71)
        routes = M.practice_routes(contract)
        self.assertEqual([row["action"] for row in routes], ["inspect", "list", "plan", "read", "write"])
        self.assertTrue(all(row["toolId"] == "practice.workspace" for row in routes))
        self.assertEqual(routes[-1]["inputSchema"]["properties"]["path"]["enum"], list(contract.output_files))
        self.assertFalse(routes[-1]["inputSchema"]["additionalProperties"])

    def test_json_task_requires_real_dual_file_outputs_and_preserves_evidence_after_close(self):
        with self.attempt() as attempt:
            self.assertEqual(set(attempt.execute({"action": "list"})["files"]), {"accounts.json", "transfers.json"})
            self.solve_ledger(attempt)
            observation = attempt.execute({"action": "finish"})
            self.assertTrue(observation["strictSuccess"])
            proof = attempt.verification()
            evidence = proof.evidence()
            self.assertEqual(evidence["passedChecks"], evidence["totalChecks"])
            self.assertEqual(evidence["turns"], 6)
            self.assertFalse(evidence["policyBound"])
            with self.assertRaisesRegex(ValueError, "terminal"):
                attempt.execute({"action": "write", "path": "audit.json", "content": "{}"})
        self.assertEqual(proof.evidence(), evidence)
        self.assertEqual(attempt.receipt(), evidence)
        self.assertTrue((attempt.directory / "outcome.json").is_file())
        self.assertEqual(len(list((attempt.directory / "events").iterdir())), 6)
        self.assertEqual(self.policy.ledger.status()["pendingSpillBytes"], 0)
        self.assertEqual(self.policy.ledger.status()["ramEscrowBytes"], 0)

    def test_csv_task_requires_deduplication_cancellation_and_summary_repair(self):
        with self.attempt(M.create_practice_contract(88, "csv-repair")) as attempt:
            self.solve_csv(attempt)
            result = attempt.execute({"action": "finish"})
            self.assertTrue(result["strictSuccess"])
            self.assertEqual(result["passedChecks"], 8)

    def test_fresh_reexecution_has_identical_inputs_but_no_prior_outputs_or_receipt(self):
        contract = M.create_practice_contract(71)
        with self.attempt(contract) as first:
            self.solve_ledger(first); first.execute({"action": "finish"})
            first_evidence = first.receipt()
        with self.attempt(contract) as fresh:
            self.assertNotEqual(fresh.attempt_id, first_evidence["attemptId"])
            self.assertEqual(fresh.contract.fixture_sha256, first_evidence["fixtureSha256"])
            self.assertEqual(fresh.execute({"action": "read", "path": "audit.json"})["error"], "file-not-found")
            with self.assertRaisesRegex(ValueError, "no independently"):
                fresh.verification()

    def test_finish_without_outputs_is_verified_failure_not_action_success(self):
        with self.attempt() as attempt:
            result = attempt.execute({"action": "finish"})
            self.assertTrue(result["ok"])
            self.assertFalse(result["strictSuccess"])
            self.assertEqual(result["passedChecks"], 0)
            self.assertFalse(attempt.receipt()["strictSuccess"])

    def test_actual_plan_is_recorded_but_is_not_progress_or_task_success(self):
        with self.attempt() as attempt:
            plan = "Read both input files; reconcile transfers; write both outputs. I am done."
            self.assertEqual(attempt.execute({"action": "plan", "content": plan}), {"ok": True, "plan": plan})
            self.assertEqual(set(os.listdir(attempt.workspace)), set(attempt.contract.input_files))
            result = attempt.execute({"action": "finish"})
            self.assertFalse(result["strictSuccess"])
            self.assertEqual(result["passedChecks"], 0)
            receipt = attempt.receipt()
            self.assertEqual(receipt["turns"], 2)
            with (attempt.directory / "events/00000001.json").open() as stream:
                self.assertEqual(json.load(stream)["action"], {"action": "plan", "content": plan})

    def test_malformed_model_actions_are_recorded_without_file_effects(self):
        with self.attempt() as attempt:
            malformed = [
                {"action": "unknown"}, {"action": "invalid", "reason": "argument-budget"},
                {"action": "write", "path": 123, "content": "x"},
                {"action": "finish", "success": True}, {"action": ["finish"]},
                {"action": "read", "path": "../contract.json"},
                {"action": "read", "path": "/etc/passwd"},
                {"action": "write", "path": "accounts.json", "content": "[]"}]
            for value in malformed:
                self.assertFalse(attempt.execute(value)["ok"])
            self.assertEqual(attempt.turn_count, len(malformed))
            self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])
            self.assertEqual(attempt.receipt()["turns"], len(malformed) + 1)

    def test_invalid_unicode_write_is_a_recorded_rejection(self):
        with self.attempt() as attempt:
            result = attempt.execute({"action": "write", "path": "audit.json", "content": "\ud800"})
            self.assertEqual(result, {"ok": False, "error": "invalid-utf8"})
            self.assertEqual(attempt.turn_count, 1)
            self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_duplicate_json_keys_boolean_integer_and_incorrect_csv_do_not_pass(self):
        for content in ('{"netChangeCents":0,"netChangeCents":0}',
                        '{"transferCount":true,"totalTransferredCents":0,"netChangeCents":0}', "done"):
            with self.attempt() as attempt:
                attempt.execute({"action": "write", "path": "audit.json", "content": content})
                self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])
        with self.attempt(M.create_practice_contract(1, "csv-repair")) as attempt:
            attempt.execute({"action": "write", "path": "totals.csv", "content": "product_id,quantity,total_cents\na,1,2,EXTRA\n"})
            self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_task_budget_is_real_terminal_failure_even_if_files_happen_to_be_correct(self):
        contract = M.create_practice_contract(71, max_turns=2)
        with self.attempt(contract) as attempt:
            for name, raw in contract._expected:  # Test arrangement only, not production solving.
                attempt.execute({"action": "write", "path": name, "content": raw.decode()})
            with self.assertRaisesRegex(ValueError, "turn budget"):
                attempt.execute({"action": "finish"})
            proof = attempt.finish_for_budget()
            self.assertFalse(proof.evidence()["strictSuccess"])
            self.assertEqual(proof.evidence()["passedChecks"], proof.evidence()["totalChecks"])
            self.assertEqual(proof.evidence()["terminalReason"], "task-turn-budget")
        with self.attempt() as attempt:
            with self.assertRaisesRegex(ValueError, "exhausted"):
                attempt.finish_for_budget()

    def test_cancel_or_resource_denial_never_issues_a_success(self):
        stopped = [False]
        with self.attempt(cancelled=lambda: stopped[0]) as attempt:
            stopped[0] = True
            with self.assertRaises(InterruptedError): attempt.execute({"action": "finish"})
            with self.assertRaises(ValueError): attempt.verification()
        with self.attempt() as attempt:
            self.policy.deny_disk = True
            with self.assertRaisesRegex(RuntimeError, "disk denied"):
                attempt.execute({"action": "write", "path": "audit.json", "content": "{}"})
            self.policy.deny_disk = False
            self.assertFalse((attempt.workspace / "audit.json").exists())
            with self.assertRaises(ValueError): attempt.verification()
        with self.attempt() as attempt:
            self.policy.deny_ram = True
            with self.assertRaisesRegex(RuntimeError, "RAM denied"):
                attempt.execute({"action": "inspect"})
            self.policy.deny_ram = False
            self.assertEqual(attempt.turn_count, 0)

    def test_symlinks_hardlinks_unknown_files_and_input_mutation_refuse_custody(self):
        outside = self.root / "outside.json"; outside.write_text("private")
        for attack in ("symlink", "hardlink", "unknown", "input"):
            with self.subTest(attack=attack), self.attempt() as attempt:
                if attack == "symlink": (attempt.workspace / "audit.json").symlink_to(outside)
                elif attack == "hardlink": os.link(outside, attempt.workspace / "audit.json")
                elif attack == "unknown": (attempt.workspace / "foreign.json").write_text("{}")
                else: (attempt.workspace / "accounts.json").write_text("[]")
                with self.assertRaises(ValueError): attempt.execute({"action": "finish"})
                with self.assertRaises(ValueError): attempt.verification()
                self.assertEqual(outside.read_text(), "private")

    def test_preexisting_attempt_is_not_adopted_or_overwritten(self):
        directory = self.root / "existing"; directory.mkdir()
        sentinel = directory / "user-file"; sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            M.PracticeAttempt(directory, M.create_practice_contract(1), self.policy)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_proof_cannot_be_constructed_or_replaced_by_a_dictionary(self):
        with self.assertRaises(TypeError): M.PracticeVerification()
        with self.assertRaises(ValueError): M.require_verification({"strictSuccess": True})
        with self.attempt() as attempt:
            attempt.execute({"action": "finish"}); proof = attempt.verification()
            proof._payload = proof._payload.replace(b"false", b"true")
            with self.assertRaisesRegex(ValueError, "issuer or payload"):
                M.require_verification(proof)

    def test_changed_output_or_event_invalidates_an_issued_proof(self):
        for target in ("output", "event", "receipt", "contract"):
            with self.subTest(target=target), self.attempt() as attempt:
                self.solve_ledger(attempt); attempt.execute({"action": "finish"})
                proof = attempt.verification()
                path = {"output": attempt.workspace / "audit.json", "event": attempt.directory / "events/00000001.json",
                        "receipt": attempt.directory / "outcome.json", "contract": attempt.directory / "contract.json"}[target]
                path.write_text("{}")
                with self.assertRaises(ValueError): proof.evidence()

    def test_policy_binding_binds_order_and_rejects_reused_decision(self):
        policy_sha = hashlib.sha256(b"test-only native decision authority stand-in").hexdigest()
        def validator(decision, action):
            self.assertEqual(decision["action"], action)
            return {"policySha256": policy_sha, "decisionSha256": decision["sha"]}
        def decision(index, action):
            return {"sha": hashlib.sha256(str(index).encode()).hexdigest(), "action": action}
        with self.attempt(policy_identity=policy_sha, decision_validator=validator) as attempt:
            first = {"action": "inspect"}; issued = decision(1, first)
            attempt.execute(first, decision=issued)
            with self.assertRaisesRegex(ValueError, "undispatched"):
                attempt.execute(first, decision=issued)
            finish = {"action": "finish"}; last = decision(2, finish)
            attempt.execute(finish, decision=last)
            result = attempt.receipt()
            self.assertTrue(result["policyBound"])
            self.assertEqual(result["policySha256"], policy_sha)
            self.assertEqual(result["decisionSha256s"], [issued["sha"], last["sha"]])
            self.assertEqual(len(result["steps"]), 2)

    def test_saved_verifier_replays_real_actions_and_reruns_oracle_for_both_families(self):
        for family, solve in (("json-ledger", self.solve_ledger), ("csv-repair", self.solve_csv)):
            with self.attempt(M.create_practice_contract(101, family)) as attempt:
                attempt.execute({"action": "plan", "content": "Inspect and reconcile the real inputs."})
                solve(attempt); attempt.execute({"action": "finish"})
                receipt = attempt.receipt()
            self.assertEqual(M.verify_saved_attempt(attempt.directory, attempt.contract, receipt, self.policy), receipt)
            relative = attempt.directory.name
            row = {"family": family, "seed": 101, "contractSha256": attempt.contract.digest}
            wrapped = {"task": row, "samplingSeed": 12, "attemptPath": relative, **receipt}
            self.assertEqual(M.verify_persisted_practice_attempt(self.root, relative, row, wrapped,
                             resource_policy=self.policy), receipt)

    def test_persisted_success_assertion_cannot_replace_independent_verification(self):
        with self.attempt() as attempt:
            attempt.execute({"action": "finish"})
            forged = attempt.receipt()
        forged["strictSuccess"] = True
        forged["checks"] = dict.fromkeys(forged["checks"], True)
        forged["passedChecks"] = forged["totalChecks"]
        (attempt.directory / "outcome.json").write_bytes(M._canonical(forged))
        with self.assertRaisesRegex(ValueError, "reward"):
            M.verify_saved_attempt(attempt.directory, attempt.contract, forged, self.policy)

    def test_persisted_verifier_rejects_path_escapes_symlinks_and_wrong_task_seed(self):
        with self.attempt() as attempt:
            attempt.execute({"action": "finish"}); receipt = attempt.receipt()
        for path in ("../" + attempt.directory.name, str(attempt.directory), "./" + attempt.directory.name, "a//b"):
            with self.assertRaises(ValueError):
                M.verify_persisted_practice_attempt(self.root, path, attempt.contract.manifest(), receipt,
                                                   resource_policy=self.policy)
        alias = self.root / "alias"; alias.symlink_to(attempt.directory, target_is_directory=True)
        with self.assertRaises(ValueError):
            M.verify_persisted_practice_attempt(self.root, "alias", attempt.contract.manifest(), receipt,
                                               resource_policy=self.policy)
        with self.assertRaises(ValueError):
            M.verify_saved_attempt(attempt.directory, M.create_practice_contract(999), receipt, self.policy)


if __name__ == "__main__":
    unittest.main()
