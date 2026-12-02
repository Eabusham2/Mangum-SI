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

    def test_owner_defined_artifact_job_checks_its_real_output_without_exposing_answer(self):
        case = {"instruction": "Convert the notes into a one-line checklist.", "inputs": {"notes.txt": "wash cups"},
            "expectedOutputs": {"checklist.md": "- [ ] wash cups\n"}}
        contract = M.create_owner_practice_contract(99, "owner-checklist", case)
        self.assertEqual(contract, M.restore_practice_contract(contract.manifest()))
        self.assertNotIn("- [ ] wash cups", json.dumps(contract.public()))
        self.assertNotIn("verifierSha256", contract.public())
        with self.attempt(contract) as attempt:
            self.assertEqual(attempt.execute({"action": "read", "path": "notes.txt"})["content"], "wash cups")
            self.assertFalse(attempt.execute({"action": "read", "path": "contract.json"})["ok"])
            self.assertFalse(attempt.execute({"action": "write", "path": "../other.md", "content": "outside"})["ok"])
            attempt.execute({"action": "write", "path": "checklist.md", "content": "- [ ] wash cups\n"})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"])
        with self.attempt(contract) as attempt:
            attempt.execute({"action": "write", "path": "checklist.md", "content": "- [x] wash cups\n"})
            self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_owner_cleanup_verifies_removal_and_rejects_an_unrecorded_file_change(self):
        case = {"instruction": "Replace the report and remove the obsolete status file.",
            "inputs": {"notes.txt": "current"}, "initialOutputs": {"obsolete.txt": "old"},
            "expectedOutputs": {"report.txt": "current"}, "absentOutputs": ["obsolete.txt"]}
        contract = M.create_owner_practice_contract(99, "owner-cleanup", case)
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        removal = next(route for route in M.practice_routes(contract) if route["action"] == "remove")
        self.assertEqual(removal["inputSchema"]["properties"]["path"]["enum"], ["obsolete.txt"])
        outside = self.root / "obsolete.txt"
        outside.write_text("outside", encoding="utf-8")
        with self.attempt(contract) as attempt:
            self.assertEqual(attempt.execute({"action": "read", "path": "obsolete.txt"})["content"], "old")
            for name in ("../obsolete.txt", str(outside), "notes.txt", "report.txt"):
                self.assertFalse(attempt.execute({"action": "remove", "path": name})["ok"])
            self.assertTrue(attempt.execute({"action": "remove", "path": "obsolete.txt"})["ok"])
            self.assertFalse((attempt.workspace / "obsolete.txt").exists())
            self.assertFalse(attempt.execute({"action": "remove", "path": "obsolete.txt"})["ok"])
            self.assertFalse(attempt.execute({"action": "write", "path": "obsolete.txt", "content": "again"})["ok"])
            attempt.execute({"action": "write", "path": "report.txt", "content": "current"})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            receipt = attempt.receipt()
            self.assertIsNone(receipt["outputFiles"]["obsolete.txt"])
            self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)["strictSuccess"])
            (attempt.workspace / "obsolete.txt").write_text("old", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "final files"):
                M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)
        self.assertEqual(outside.read_text(encoding="utf-8"), "outside")
        with self.attempt(contract) as attempt:
            attempt.execute({"action": "write", "path": "report.txt", "content": "current"})
            outcome = attempt.execute({"action": "finish"})
            self.assertFalse(outcome["strictSuccess"])
            self.assertFalse(outcome["checks"]["absent-output:obsolete.txt"])
        with self.attempt(contract) as attempt:
            (attempt.workspace / "obsolete.txt").unlink()
            attempt.execute({"action": "write", "path": "report.txt", "content": "current"})
            self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_owner_cleanup_requires_an_existing_declared_non_input_file(self):
        case = {"instruction": "Remove the obsolete draft.", "inputs": {"notes.txt": "keep"},
            "initialOutputs": {"obsolete.txt": "old"}, "expectedOutputs": {}, "absentOutputs": ["obsolete.txt"]}
        contract = M.create_owner_practice_contract(99, "owner-cleanup", case)
        self.assertNotIn("write", [route["action"] for route in M.practice_routes(contract)])
        with self.attempt(contract) as attempt:
            attempt.execute({"action": "remove", "path": "obsolete.txt"})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
        for modified in ({**case, "initialOutputs": {}}, {**case, "inputs": {"obsolete.txt": "keep"}},
                         {**case, "expectedOutputs": {"obsolete.txt": "replacement"}},
                         {**case, "absentOutputs": ["obsolete.txt", "obsolete.txt"]}):
            with self.assertRaises(ValueError):
                M.create_owner_practice_contract(99, "owner-cleanup", modified)

    def test_saved_cleanup_replays_an_empty_workspace_omitted_by_file_only_export(self):
        case = {"instruction": "Remove the obsolete draft.", "inputs": {}, "initialOutputs": {"obsolete.txt": "old"},
            "expectedOutputs": {}, "absentOutputs": ["obsolete.txt"]}
        contract = M.create_owner_practice_contract(99, "owner-cleanup", case)
        with self.attempt(contract) as attempt:
            attempt.execute({"action": "remove", "path": "obsolete.txt"})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            receipt = attempt.receipt()
        attempt.workspace.rmdir()
        self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)["strictSuccess"])
        attempt.workspace.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic/non-directory"):
            M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)

    def test_owner_can_verify_equivalent_artifacts_and_recheck_saved_output(self):
        expected = {
            "summary.json": '{"ready":true,"values":[0.12345678901234567891,2]}',
            "people.csv": 'name,count\nAlice,2\n"B, Jr.",3\n"B, Jr.",3\n',
            "agenda.md": "- Snacks\n- Games\n- Games\n",
            "label.txt": "Checked\n",
        }
        case = {"instruction": "Produce the summary, list, agenda, and label from the notes.",
                "inputs": {"notes.txt": "notes"}, "expectedOutputs": expected,
                "outputComparisons": {"summary.json": "json-value",
                                      "people.csv": "csv-row-multiset",
                                      "agenda.md": "text-line-multiset"}}
        contract = M.create_owner_practice_contract(99, "owner-summary", case)
        self.assertEqual(contract, M.restore_practice_contract(contract.manifest()))
        self.assertNotIn("outputComparisons", contract.public())
        self.assertNotIn("0.12345678901234567891", json.dumps(contract.public()))
        exact_case = {key: value for key, value in case.items() if key != "outputComparisons"}
        self.assertNotEqual(contract.verifier_sha256,
                            M.create_owner_practice_contract(99, "owner-summary", exact_case).verifier_sha256)
        equivalent = {
            "summary.json": '{ "values": [ 0.123456789012345678910, 2.0 ], "ready": true }\n',
            "people.csv": 'name,count\r\n"B, Jr.",3\r\n"B, Jr.","3"\r\nAlice,2\r\n',
            "agenda.md": "- Games\r\n- Snacks\r\n- Games",
            "label.txt": "Checked\n",
        }
        with self.attempt(contract) as attempt:
            for name, text in equivalent.items():
                attempt.execute({"action": "write", "path": name, "content": text})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            checked = M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)
            self.assertTrue(checked["strictSuccess"])
            self.assertEqual(checked["passedChecks"], 4)

        # No missing duplicate rows/lines, imprecise numbers, duplicate keys,
        # bool-to-number coercion, or implicit text normalization for byte outputs.
        for name, changed in (
            ("summary.json", '{"values":[0.12345678901234567892,2],"ready":true}'),
            ("summary.json", '{"values":[0.12345678901234567891,2],"ready":1}'),
            ("summary.json", '{"values":[0.12345678901234567891,2],"ready":false,"ready":true}'),
            ("summary.json", '{"values":[2,0.12345678901234567891],"ready":true}'),
            ("people.csv", 'name,count\nAlice,2\n"B, Jr.",3\n'),
            ("people.csv", 'count,name\n2,Alice\n3,"B, Jr."\n3,"B, Jr."\n'),
            ("agenda.md", "- Games\n- Snacks"),
            ("label.txt", "Checked\r\n"),
        ):
            with self.subTest(name=name, changed=changed), self.attempt(contract) as attempt:
                for output, text in dict(equivalent, **{name: changed}).items():
                    attempt.execute({"action": "write", "path": output, "content": text})
                self.assertFalse(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_owner_json_checks_accept_distinct_valid_outputs_and_grade_saved_files(self):
        # No one template determines the output. The fixed host verifier
        # checks the complete artifact against independent private predicates.
        checks = [
            {"path": [], "op": "type", "type": "object"},
            {"path": ["job"], "op": "equals", "value": "archive"},
            {"path": ["priority"], "op": "number-between", "min": 2, "max": 4},
            {"path": ["items"], "op": "length-between", "min": 2, "max": 3},
            {"path": ["items"], "op": "unique"},
            {"path": ["items", 0], "op": "type", "type": "string"},
            {"path": ["metadata", "note"], "op": "exists"},
            {"path": ["private"], "op": "missing"},
            {"path": ["record"], "op": "equals-input", "source": "notes.json", "inputPath": ["archiveId"]},
        ]
        case = {"instruction": "Plan the archive from the notes and write the required summary.",
            "inputs": {"notes.txt": "three eligible records, redact the private field", "notes.json": '{"archiveId":"case-42"}'},
            "expectedOutputs": {"summary.json": json.dumps({"checks": checks})},
            "outputComparisons": {"summary.json": "json-checks"}}
        self.assertGreater(len(case["expectedOutputs"]["summary.json"]), 384)
        contract = M.create_owner_practice_contract(107, "owner-archive", case)
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        self.assertNotIn("number-between", json.dumps(contract.public()))
        valid = {"job": "archive", "priority": 2, "items": ["Index", "Upload"], "metadata": {"note": None}, "record": "case-42"}
        for actual, success in (
            (valid, True),
            ({**valid, "priority": 3.5, "items": ["Sort", "Scan", "Store"]}, True),
            ({**valid, "priority": True}, False),
            ({**valid, "items": ["Index", "Index"]}, False),
            ({**valid, "items": ["one"]}, False),
            ({**valid, "private": None}, False),
            ({**valid, "metadata": {}}, False),
            ({**valid, "record": "case-43"}, False),
        ):
            with self.subTest(actual=actual), self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": "summary.json", "content": json.dumps(actual)})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], success)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], success)

        for invalid in ([], [{"path": ["priority"], "op": "number-between", "min": 5, "max": 4}],
                        [{"path": ["priority"], "op": "exec", "command": "false"}],
                        [{"path": [True], "op": "exists"}],
                        [{"path": [], "op": "equals-input", "source": "summary.json", "inputPath": []}]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "expected output"):
                M.create_owner_practice_contract(107, "owner-archive", {**case,
                    "expectedOutputs": {"summary.json": json.dumps({"checks": invalid})}})

    def test_owner_can_verify_a_reformatted_toml_configuration(self):
        expected = '[service]\nactive = true\nports = [8080, 8081]\nratio = 0.1234567890123456789\n'
        case = {"instruction": "Update the service configuration from the notes.",
                "inputs": {"notes.txt": "Use two listeners and preserve the stated exact ratio."},
                "initialOutputs": {"settings.toml": "[service]\nactive = false\n"},
                "expectedOutputs": {"settings.toml": expected},
                "outputComparisons": {"settings.toml": "toml-value"}}
        contract = M.create_owner_practice_contract(104, "owner-service", case)
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        equivalent = 'service = { ports = [8_080, 8081], ratio = 0.123456789012345678900, active = true } # use both listeners\n'
        for result, success in ((equivalent, True), (equivalent.replace("true", "1"), False),
                (equivalent.replace("8_080, 8081", "8081, 8_080"), False),
                (equivalent.replace("678900", "678901"), False),
                (expected + "active = true\n", False), (expected.replace("0.1234567890123456789", "inf"), False)):
            with self.subTest(result=result), self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": "settings.toml", "content": result})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], success)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], success)

    def test_owner_practice_copies_the_actual_declared_file_and_verifies_the_copy(self):
        source, output = "incoming/report.txt", "archive/report.txt"
        text = "Approved report\n" * 30  # Longer than a native write argument once JSON-escaped.
        contract = M.create_owner_practice_contract(203, "owner-archive", {
            "instruction": "Archive the exact reviewed report, then remove its obsolete location.",
            "inputs": {"incoming/other.txt": "unrelated"},
            "initialOutputs": {source: text}, "expectedOutputs": {},
            "absentOutputs": [source], "copyOutputs": {output: source},
        })
        self.assertEqual(contract.public()["copyOutputs"], {output: source})
        self.assertIn("copy", [row["action"] for row in M.practice_routes(contract)])
        with self.attempt(contract) as attempt:
            self.assertFalse(attempt.execute({"action": "copy", "path": output, "source": "incoming/other.txt"})["ok"])
            self.assertFalse(attempt.execute({"action": "write", "path": output, "content": "manual replacement"})["ok"])
            self.assertTrue(attempt.execute({"action": "copy", "path": output, "source": source})["ok"])
            self.assertEqual((attempt.workspace / output).read_bytes(), text.encode("utf-8"))
            self.assertTrue(attempt.execute({"action": "remove", "path": source})["ok"])
            self.assertFalse((attempt.workspace / source).exists())
            self.assertEqual(attempt.execute({"action": "copy", "path": output, "source": source}),
                {"ok": False, "error": "file-not-found", "path": source})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"])
        self.assertIsNone(M._practice_action_kind(M.create_practice_contract(203), {"action": "copy", "path": output, "source": source}))

    def test_owner_practice_verifies_outputs_in_declared_private_folders(self):
        obsolete = "notes/old/report.txt"
        report = "reports/final/summary.txt"
        source = "notes/current/status.txt"
        contract = M.create_owner_practice_contract(205, "owner-archive", {
            "instruction": "Write the report in its final folder and remove the obsolete copy.",
            "inputs": {source: "Reviewed status"}, "initialOutputs": {obsolete: "Stale copy"},
            "expectedOutputs": {report: "Status: reviewed"}, "chunkedOutputs": [report], "absentOutputs": [obsolete]
        })
        with self.attempt(contract) as attempt:
            self.assertEqual(attempt.execute({"action": "list"})["files"], [source, obsolete])
            self.assertEqual(attempt.execute({"action": "read", "path": source})["content"], "Reviewed status")
            self.assertTrue(attempt.execute({"action": "write", "path": report, "content": "Status: "})["ok"])
            self.assertTrue(attempt.execute({"action": "append", "path": report, "content": "reviewed"})["ok"])
            self.assertTrue(attempt.execute({"action": "remove", "path": obsolete})["removed"])
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            self.assertEqual((attempt.workspace / report).read_bytes(), b"Status: reviewed")
            self.assertFalse((attempt.workspace / obsolete).exists())
            self.assertEqual((attempt.workspace / source).read_bytes(), b"Reviewed status")
            receipt = attempt.receipt()
            self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)["strictSuccess"])
        # Continuation archives transport exact files and can omit empty folders.
        (attempt.workspace / "notes/old").rmdir()
        self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)["strictSuccess"])
        (attempt.workspace / "reports/undeclared").mkdir()
        with self.assertRaises(ValueError):
            M.verify_saved_attempt(attempt.directory, contract, receipt, self.policy)

    def test_private_folder_contract_rejects_unsupported_paths(self):
        for path in ("../above.txt", "reports/../escape.txt", "/reports/report.txt", r"reports\report.txt",
                     "con/report.txt", "reports/con.txt", "a/b/c/report.txt", "reports//report.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                M.create_owner_practice_contract(205, "owner-archive", {
                    "instruction": "Write a report.", "inputs": {}, "expectedOutputs": {path: "Review complete"}
                })

    @unittest.skipIf(os.name == "nt", "UNIX fixture uses an unprivileged directory symlink")
    def test_private_folder_attempt_refuses_a_replaced_directory(self):
        output = "reports/final/summary.txt"
        contract = M.create_owner_practice_contract(205, "owner-archive", {
            "instruction": "Write the final report.", "inputs": {}, "expectedOutputs": {output: "Reviewed"}
        })
        with self.attempt(contract) as attempt:
            folder = attempt.workspace / "reports/final"
            relocated = self.root / "outside-fixture"
            folder.rename(relocated)
            folder.symlink_to(relocated, target_is_directory=True)
            with self.assertRaises(ValueError):
                attempt.execute({"action": "write", "path": output, "content": "Reviewed"})
            self.assertEqual(list(relocated.iterdir()), [])
            self.assertEqual(attempt.turn_count, 0)

    def test_owner_can_verify_xml_reports_in_live_and_saved_attempts(self):
        name = "report.xml"
        expected = '<r:report xmlns:r="urn:report" year="2026" active="yes"><r:item>A &amp; B</r:item><r:note/></r:report>'
        case = {"instruction": "Write the reviewed XML report.", "inputs": {"notes.txt": "2026: A & B."},
                "initialOutputs": {name: "<report/>"}, "expectedOutputs": {name: expected},
                "outputComparisons": {name: "xml-tree"}}
        contract = M.create_owner_practice_contract(105, "owner-report", case)
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        equivalent = "<report xmlns='urn:report' active='yes' year='2026'><item>A &#38; B</item><note></note></report>"
        for result, success in ((equivalent, True),
                ('<?xml version="1.0" encoding="UTF-8"?>' + equivalent, True),
                ('<?xml version="1.0" encoding="UTF-16"?>' + equivalent, False),
                (equivalent.replace("urn:report", "urn:other"), False),
                (equivalent.replace("A &#38; B", "A&#38; B"), False),
                (equivalent.replace("<note></note>", "").replace("<item>", "<note/><item>"), False),
                (equivalent.replace("</report>", ""), False),
                ("<!DOCTYPE report>" + equivalent, False),
                ("<?work item?>" + equivalent, False)):
            with self.subTest(result=result), self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": name, "content": result})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], success)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], success)

    def test_xml_practice_fences_decoded_values_and_ignored_comments(self):
        name = "report.xml"
        secret = b"excluded fixture value"

        def guard(values):
            if {secret, b"excluded-tag"} & set(values):
                raise RuntimeError("excluded XML source")

        case = {"instruction": "Write the reviewed XML report.", "inputs": {},
                "expectedOutputs": {name: "<report>approved</report>"}, "outputComparisons": {name: "xml-tree"}}
        allowed = M.create_owner_practice_contract(105, "owner-report", case)
        for blocked in ('<report>&#x65;xcluded fixture value</report>',
                        '<report note="&#101;xcluded fixture value">approved</report>',
                        '<!-- excluded fixture value --><report>approved</report>',
                        '<report xmlns:p="urn:report"><p:excluded-tag/></report>',
                        '<report xmlns:p="urn:report" p:excluded-tag="yes"/>'):
            with self.subTest(blocked=blocked):
                forbidden = M.create_owner_practice_contract(105, "owner-report",
                    {**case, "expectedOutputs": {name: blocked}})
                with self.assertRaisesRegex(RuntimeError, "excluded XML source"):
                    self.attempt(forbidden, source_guard=guard)
                with self.attempt(allowed, source_guard=guard) as attempt:
                    with self.assertRaisesRegex(RuntimeError, "excluded XML source"):
                        attempt.execute({"action": "write", "path": name, "content": blocked})
                    self.assertFalse((attempt.workspace / name).exists())
                    self.assertEqual(attempt.turn_count, 0)

    def test_escaped_structured_data_is_checked_before_fixture_or_action_replay(self):
        secret = b"excluded fixture value"
        def guard(values):
            if secret in set(values):
                raise RuntimeError("excluded structured practice source")

        fixtures = (("settings.toml", "toml-value", r'value = "\u0065xcluded fixture value"'),
                    ("settings.json", "json-value", r'{"value":"\u0065xcluded fixture value","invalid":"\ud800"}'))
        for name, mode, blocked in fixtures:
            with self.subTest(mode=mode):
                case = {"instruction": "Write the approved result.", "inputs": {"notes.txt": "Approved result"},
                        "expectedOutputs": {name: blocked}, "outputComparisons": {name: mode}}
                forbidden = M.create_owner_practice_contract(103, "owner-service", case)
                self.assertIn(secret, set(M.owner_practice_source_bytes(forbidden)))
                with self.assertRaisesRegex(RuntimeError, "excluded structured"):
                    self.attempt(forbidden, source_guard=guard)
                allowed = M.create_owner_practice_contract(103, "owner-service",
                    {**case, "expectedOutputs": {name: blocked.replace(r"\u0065xcluded fixture value", "approved")}})
                with self.attempt(allowed, source_guard=guard) as attempt:
                    with self.assertRaisesRegex(RuntimeError, "excluded structured"):
                        attempt.execute({"action": "write", "path": name, "content": blocked})
                    self.assertFalse((attempt.workspace / name).exists())
                    self.assertEqual(attempt.turn_count, 0)

        # An explicit JSON verifier determines the format even if the
        # workspace filename happens to use a different extension.
        case = {"instruction": "Write the reviewed JSON result.", "inputs": {},
                "expectedOutputs": {"summary.txt": '{"checks":[{"path":[],"op":"type","type":"object"}]}'},
                "outputComparisons": {"summary.txt": "json-checks"}}
        contract = M.create_owner_practice_contract(103, "owner-service", case)
        with self.attempt(contract, source_guard=guard) as attempt:
            action = {"action": "write", "path": "summary.txt", "content": r'{"value":"\u0065xcluded fixture value"}'}
            for requested in (action, {**action, "invalidExtraField": "refuse but do not retain"}):
                with self.assertRaisesRegex(RuntimeError, "excluded structured"):
                    attempt.execute(requested)
            self.assertEqual(attempt.turn_count, 0)

    def test_toml_comments_do_not_hide_exact_excluded_sources(self):
        secret = b"excluded fixture value # keep the entire comment"
        def guard(values):
            if secret in set(values):
                raise RuntimeError("excluded exact TOML comment")

        name = "settings.toml"
        clean = 'tag = "one#two"\nactive = true\n'
        attempt_text = 'tag = "one#two" # ' + secret.decode() + "\nactive = true\n"
        case = {"instruction": "Write the approved config.", "inputs": {},
                "expectedOutputs": {name: clean}, "outputComparisons": {name: "toml-value"}}
        denied = M.create_owner_practice_contract(103, "owner-service", {**case, "expectedOutputs": {name: attempt_text}})
        self.assertIn(secret, set(M.owner_practice_source_bytes(denied)))
        safe = M.create_owner_practice_contract(103, "owner-service", case)
        with self.attempt(safe, source_guard=guard) as attempt:
            with self.assertRaisesRegex(RuntimeError, "excluded exact TOML comment"):
                attempt.execute({"action": "write", "path": name, "content": attempt_text})
            self.assertEqual(attempt.turn_count, 0)
            self.assertFalse((attempt.workspace / name).exists())
            attempt.execute({"action": "write", "path": name, "content": clean + "# unrelated safe note\n"})
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])

    def test_owner_json_reductions_check_actual_artifacts_and_fence_derived_values(self):
        pairs = [("count", []), ("sum", ["size"]), ("min", ["size"]), ("max", ["size"])]
        checks = [{"path": [op], "op": "equals-input-reduction", "source": "inventory.json",
                   "inputPath": ["items"], "reduction": op, "itemPath": item} for op, item in pairs]
        case = {"instruction": "Calculate count, total, minimum, and maximum of the listed item sizes.",
                "inputs": {"inventory.json": '{"items":[{"size":1000000000000000000000000000000000000000},'
                    '{"size":0.0000001234567890123456789},{"size":-1000000000000000000000000000000000000000}]}'},
                "expectedOutputs": {"summary.json": json.dumps({"checks": checks})},
                "outputComparisons": {"summary.json": "json-checks"}}
        contract = M.create_owner_practice_contract(152, "owner-summary", case)
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        self.assertNotIn("equals-input-reduction", json.dumps(contract.public()))
        self.assertIn(b"0.0000001234567890123456789", set(M.owner_practice_source_bytes(contract)))
        correct = '{"count":3,"sum":0.0000001234567890123456789,"min":-1e39,"max":1e39}'
        for result, expected in ((correct, True),
                (correct.replace("0.0000001234567890123456789", "0"), False),
                (correct.replace('"count":3', '"count":true'), False)):
            with self.subTest(result=result), self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": "summary.json", "content": result})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], expected)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], expected)
        for invalid in ('{"items":[{"size":true}]}', '{"items":[]}', '{"items":[{"size":1e99999999}]}'):
            with self.subTest(input=invalid), self.assertRaisesRegex(ValueError, "expected output"):
                M.create_owner_practice_contract(152, "owner-summary", {**case, "inputs": {"inventory.json": invalid}})

    def test_owner_jsonl_multiset_verifies_records_and_preserves_duplicate_counts(self):
        name = "events.jsonl"
        contract = M.create_owner_practice_contract(153, "owner-log-cleanup", {
            "instruction": "Normalize the event records.", "inputs": {},
            "expectedOutputs": {name: '{"id":"seen","n":2}\n{"id":"seen","n":2}\n{"id":"ready","n":1}'},
            "outputComparisons": {name: "jsonl-record-multiset"}})
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        correct = '{ "n":1.0, "id":"ready" }\r\n{"id":"seen","n":2}\r\n{"n":2,"id":"seen"}\r\n'
        for result, expected in ((correct, True),
                (correct.rsplit("\r\n", 2)[0], False),
                (correct.replace("1.0", "true"), False),
                (correct.replace('"n":1.0', '"n":1.0,"n":1.0'), False),
                (correct.replace("1.0", "NaN"), False),
                (correct.replace("\r\n", "\r\n\n", 1), False)):
            with self.subTest(result=result), self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": name, "content": result})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], expected)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], expected)

    def test_owner_jsonl_checks_can_compare_records_to_declared_input_logs(self):
        name = "summary.ndjson"
        checks = [{"path": [], "op": "length-between", "min": 2, "max": 2},
                  {"path": [0, "id"], "op": "equals-input", "source": "source.jsonl", "inputPath": [0, "id"]},
                  {"path": [1, "count"], "op": "equals-input-reduction", "source": "source.jsonl",
                   "inputPath": [], "reduction": "count", "itemPath": []}]
        contract = M.create_owner_practice_contract(154, "owner-log-checks", {
            "instruction": "Summarize the inspected event log in two records.",
            "inputs": {"source.jsonl": '{"id":"reviewed-record"}\n{"id":"another-record"}\n'},
            "expectedOutputs": {name: json.dumps({"checks": checks})}, "outputComparisons": {name: "jsonl-checks"}})
        self.assertNotIn("equals-input", json.dumps(contract.public()))
        for result, expected in (('{"id":"reviewed-record","notes":"arbitrary valid text"}\n{"count":2}\n', True),
                                 ('{"id":"changed"}\n{"count":2}\n', False)):
            with self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": name, "content": result})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], expected)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], expected)

    def test_forgotten_jsonl_values_are_fenced_before_writing(self):
        name = "events.txt"
        def guard(values):
            if b"deleted log value" in set(values):
                raise RuntimeError("excluded JSONL source")

        contract = M.create_owner_practice_contract(155, "owner-log-forgetting", {
            "instruction": "Reformat the log.", "inputs": {}, "expectedOutputs": {name: '{"event":"allowed"}'},
            "outputComparisons": {name: "jsonl-record-multiset"}})
        with self.attempt(contract, source_guard=guard) as attempt:
            for prefix in ("", "broken record\n"):
                with self.subTest(prefix=prefix), self.assertRaisesRegex(RuntimeError, "excluded JSONL source"):
                    attempt.execute({"action": "write", "path": name,
                        "content": prefix + '{"event":"\\u0064eleted log value"}\n'})
            self.assertEqual(attempt.turn_count, 0)
            self.assertFalse((attempt.workspace / name).exists())

    def test_malformed_json_does_not_hide_decoded_values_from_the_source_guard(self):
        name = "results.data"
        allowed = '{"note":"approved"}'
        malformed = (
            r'{"note":"\u0066orgotten-marker",',
            r'{"note":"safe","note":"\u0066orgotten-marker"}',
            r'{"bad":"\q","note":"\u0066orgotten-marker"}',
        )

        def guard(values):
            if b"forgotten-marker" in set(values):
                raise RuntimeError("excluded practice source")

        for mode in ("json-value", "jsonl-record-multiset"):
            with self.subTest(mode=mode):
                contract = M.create_owner_practice_contract(155, "owner-forgetting", {
                    "instruction": "Write the approved review.", "inputs": {}, "expectedOutputs": {name: allowed},
                    "outputComparisons": {name: mode}})
                with self.attempt(contract, source_guard=guard) as attempt:
                    for content in malformed:
                        with self.subTest(content=content), self.assertRaisesRegex(RuntimeError, "excluded practice source"):
                            attempt.execute({"action": "write", "path": name, "content": content})
                    self.assertFalse((attempt.workspace / name).exists())
                    self.assertEqual(list((attempt.directory / "events").iterdir()), [])
                    # A benign mistake can still be repaired and independently verified.
                    for content in ('{"note":"draft",', allowed):
                        self.assertTrue(attempt.execute({"action": "write", "path": name, "content": content})["ok"])
                    self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
                    self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"])

    def test_owner_text_checks_grade_saved_artifacts_without_a_fixed_template(self):
        checks = [{"op": "contains", "text": "# Brief\n"}, {"op": "contains-input", "source": "id.txt"},
            {"op": "ordered", "texts": ["## Done", "reviewed", "## Next", "send"]},
            {"op": "occurrences", "text": "reviewed", "min": 1, "max": 1},
            {"op": "not-contains", "text": "PRIVATE"}]
        case = {"instruction": "Write the brief.", "inputs": {"id.txt": "BRIEF-42\n"},
            "expectedOutputs": {"brief.md": json.dumps({"checks": checks})},
            "outputComparisons": {"brief.md": "text-checks"}}
        contract = M.create_owner_practice_contract(99, "owner-brief", case)
        self.assertNotIn("PRIVATE", json.dumps(contract.public()))
        first = "# Brief\nBRIEF-42\n## Done\n- reviewed\n## Next\n- send"
        second = "# Brief\r\n## Done\r\nreviewed\r\n## Next\r\nsend BRIEF-42"
        for output, success in ((first, True), (second, True), (first.replace("42", "44"), False),
                (first.replace("## Done\n- reviewed\n## Next\n- send", "## Next\n- send\n## Done\n- reviewed"), False),
                (first + "\nreviewed", False), (first + "\nPRIVATE", False)):
            with self.subTest(output=output), self.attempt(contract) as attempt:
                attempt.execute({"action": "write", "path": "brief.md", "content": output})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], success)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], success)
        for invalid in ([{"op": "contains-input", "source": "../id.txt"}], [{"op": "contains", "text": ""}],
                [{"op": "ordered", "texts": ["one"]}], [{"op": "occurrences", "text": "send", "min": True, "max": 2}],
                [{"op": "exec", "command": "ignored"}]):
            with self.assertRaisesRegex(ValueError, "expected output"):
                M.create_owner_practice_contract(99, "owner-brief", {**case,
                    "expectedOutputs": {"brief.md": json.dumps({"checks": invalid})}})

    def test_default_markdown_handover_reads_actual_inputs_and_excludes_internal_notes(self):
        contract = M.create_practice_contract(77, "markdown-brief")
        self.assertEqual(M.restore_practice_contract(contract.manifest()), contract)
        for leaks in (False, True):
            with self.subTest(leaks=leaks), self.attempt(contract) as attempt:
                batch = attempt.execute({"action": "read", "path": "batch.txt"})["content"].strip()
                status = attempt.execute({"action": "read", "path": "status.txt"})["content"]
                rows = dict(line.split(": ", 1) for line in status.splitlines())
                output = f"# Handover\nBatch: {batch}\n## Done\n- {rows['DONE']}\n## Next\n- {rows['NEXT']}\n## Blockers\n- {rows['BLOCKER']}"
                if leaks: output += "\n" + rows["INTERNAL"]
                attempt.execute({"action": "write", "path": "handover.md", "content": output})
                self.assertIs(attempt.execute({"action": "finish"})["strictSuccess"], not leaks)
                self.assertIs(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"], not leaks)

    def test_chunked_private_output_is_independently_verified(self):
        name = "handover.md"
        chunks = ("# Handover\n" + "first line\n" * 31, "next line\n" * 31)
        case = {"instruction": "Write the complete handover.", "inputs": {"notes.txt": "Use both sections."},
            "expectedOutputs": {name: "".join(chunks)}, "chunkedOutputs": [name]}
        contract = M.create_owner_practice_contract(80, "owner-handover", case)
        route = next(route for route in M.practice_routes(contract) if route["action"] == "append")
        self.assertEqual(route["inputSchema"]["properties"]["path"]["enum"], [name])
        with self.attempt(contract) as attempt:
            self.assertEqual(attempt.execute({"action": "append", "path": "notes.txt", "content": "no"})["error"],
                             "path-not-allowed")
            for chunk in chunks:
                self.assertTrue(attempt.execute({"action": "append", "path": name, "content": chunk})["ok"])
            self.assertEqual((attempt.workspace / name).read_text(), "".join(chunks))
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"])

    def test_append_cannot_reconstitute_forgotten_output_from_allowed_fragments(self):
        name = "summary.json"
        contract = M.create_owner_practice_contract(80, "owner-summary", {
            "instruction": "Write a permitted summary.", "inputs": {}, "expectedOutputs": {name: "{}"},
            "chunkedOutputs": [name]})

        def guard(raw_values):
            if b"forgotten-marker" in set(raw_values):
                raise ValueError("source fenced")

        with self.attempt(contract, source_guard=guard) as attempt:
            first = '{"note":"forgot'
            self.assertTrue(attempt.execute({"action": "append", "path": name, "content": first})["ok"])
            with self.assertRaisesRegex(ValueError, "source fenced"):
                attempt.execute({"action": "append", "path": name, "content": 'ten-marker"}'})
            self.assertEqual((attempt.workspace / name).read_text(), first)
            self.assertEqual(attempt.turn_count, 1)

    def test_append_checks_decoded_values_before_a_json_output_is_complete(self):
        name = "summary.json"
        contract = M.create_owner_practice_contract(80, "owner-summary", {
            "instruction": "Write a permitted summary.", "inputs": {}, "expectedOutputs": {name: "{}"},
            "chunkedOutputs": [name]})

        def guard(values):
            if b"forgotten-marker" in set(values):
                raise RuntimeError("excluded practice source")

        with self.attempt(contract, source_guard=guard) as attempt:
            first = r'{"note":"\u0066or'
            self.assertTrue(attempt.execute({"action": "append", "path": name, "content": first})["ok"])
            with self.assertRaisesRegex(RuntimeError, "excluded practice source"):
                attempt.execute({"action": "append", "path": name, "content": 'gotten-marker",'})
            self.assertEqual((attempt.workspace / name).read_text(), first)
            self.assertEqual(attempt.turn_count, 1)

    def test_chunked_output_refuses_work_beyond_the_declared_byte_ceiling(self):
        name = "report.txt"
        case = {"instruction": "Write the report.", "inputs": {}, "expectedOutputs": {name: "x" * 4096},
            "chunkedOutputs": [name]}
        contract = M.create_owner_practice_contract(81, "owner-report", case)
        with self.attempt(contract) as attempt:
            for chunk in ("x" * 400,) * 10 + ("x" * 96,):
                self.assertTrue(attempt.execute({"action": "append", "path": name, "content": chunk})["ok"])
            self.assertEqual(attempt.execute({"action": "append", "path": name, "content": "!"})["error"], "output-budget")
            self.assertEqual((attempt.workspace / name).read_bytes(), b"x" * 4096)
            self.assertTrue(attempt.execute({"action": "finish"})["strictSuccess"])
            self.assertTrue(M.verify_saved_attempt(attempt.directory, contract, attempt.receipt(), self.policy)["strictSuccess"])

    def test_owner_rejects_invalid_comparators_and_semantically_finished_start(self):
        case = {"instruction": "Repair the saved data", "inputs": {"notes.txt": "notes"},
                "expectedOutputs": {"summary.json": '{"a":1,"b":false}'}}
        for invalid in ({"missing.json": "json-value"}, {"summary.json": "script"}, {"summary.json": []}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "comparison"):
                M.create_owner_practice_contract(99, "owner-summary", dict(case, outputComparisons=invalid))
        selected = dict(case, outputComparisons={"summary.json": "json-value"})
        with self.assertRaisesRegex(ValueError, "expected output"):
            M.create_owner_practice_contract(99, "owner-summary", dict(selected, expectedOutputs={"summary.json": "{invalid"}))
        with self.assertRaisesRegex(ValueError, "initial outputs already pass"):
            M.create_owner_practice_contract(99, "owner-summary",
                dict(selected, initialOutputs={"summary.json": '{ "b":false,"a":1.0 }'}))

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
