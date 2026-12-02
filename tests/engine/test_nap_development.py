"""Real temporary JSONL/quota transactions; no brain/model construction or training."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


PACKAGE = "_omni_nap_development_components"
if PACKAGE not in sys.modules:
    package = ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
    sys.modules[PACKAGE] = package
M = importlib.import_module(PACKAGE + ".nap_development")
G = importlib.import_module(PACKAGE + ".registered_geometry_holdouts")
P = importlib.import_module(PACKAGE + ".persistence")
Q = importlib.import_module(PACKAGE + ".shared_resource_ledger")
U = importlib.import_module(PACKAGE + ".unlearning_fence")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Policy:
    """Explicit synthetic residency, real shared-quota/owned-file accounting."""
    def __init__(self, root, pool=16 * 1024 * 1024, ram=32 * 1024 * 1024):
        self.ledger = Q.SharedResourceLedger(Path(root) / "quota.sqlite3")
        self.ram = ram
        self.ledger.register_owner("nap-component", pool, ram)
        self.readings = []

    def reserve_spill(self, count, purpose):
        return self.ledger.reserve("nap-component", "spill", count)

    def reserve_ram(self, count, purpose):
        self.readings.append((count, purpose))
        return self.ledger.reserve("nap-component", "ram", count,
            ram_budget_bytes=self.ram, observed_ram_bytes=0, verified=True)

    def status(self, **kwargs):
        return {"memoryPressure": False, "diskPressure": False}


class NapDevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.engine = self.root / "engine"
        self.engine.mkdir()
        self.env = patch.dict(os.environ, {"OMNI_UNLEARNING_SOURCE_FENCE_ROOT": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.policy = Policy(self.root)
        self.brain = SimpleNamespace(engine_path=self.engine, brain_id="nap-fixture", resource_policy=self.policy,
            geometry_holdout_registration=None, nap_development_registration=None)
        P.atomic_write_json(self.engine / "brain.json", {"brain_id": self.brain.brain_id})
        def save():
            metadata = P.read_json(self.engine / "brain.json")
            metadata.update(geometry_holdout_registration=self.brain.geometry_holdout_registration,
                nap_development_registration=self.brain.nap_development_registration)
            P.atomic_write_json(self.engine / "brain.json", metadata)
        self.brain.save = save
        self.normal_save = save
        token = self.root / "final-token.jsonl"
        token.write_text(json.dumps({"text": "final token target"}) + "\n")
        tool = self.root / "final-tool.jsonl"
        tool.write_text(json.dumps({"context": "final tool context", "schemas": [], "expectedIndex": 0, "arguments": {}}) + "\n")
        media = self.root / "final-image.bin"
        media.write_bytes(b"component inventory only; no image decoder invoked")
        G.register_geometry_holdouts(self.brain, {
            "token": [{"path": str(token), "records": 1}],
            "tool": [{"path": str(tool), "records": 1}],
            "modality": [{"path": str(media), "kind": "image", "conditionText": "final image condition"}],
        })

    def source(self, texts=("development first", "development second"), *, raw=None, records=None):
        path = self.root / ("source-" + str(len(list(self.root.iterdir()))) + ".jsonl")
        path.write_bytes(raw if raw is not None else b"".join(
            (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8") for text in texts))
        return [{"path": str(path), "records": len(texts) if records is None else records}]

    def register(self, texts=("development first", "development second"), **kwargs):
        return M.register_nap_development(self.brain, self.source(texts), **kwargs)

    def loaded(self, **kwargs):
        return M.load_nap_development(self.engine, policy=self.policy, brain=self.brain, **kwargs)

    def assert_no_pending(self):
        status = self.policy.ledger.status()
        self.assertEqual(status["pendingSpillBytes"], 0)
        self.assertEqual(status["ramEscrowBytes"], 0)

    def test_registration_binds_every_literal_record_and_hash_sidecar(self):
        texts = ("  preserve whitespace 🙂\nline two  ", "development second")
        sources = self.source(texts)
        original = Path(sources[0]["path"]).read_bytes()
        result = M.register_nap_development(self.brain, sources)
        self.assertEqual(result["examples"], 2)
        self.assertEqual(result, self.loaded())
        entry = result["files"][0]
        self.assertEqual((self.engine / entry["path"]).read_bytes(), original)
        expected_index = "".join(digest(text) + "\n" for text in texts).encode("ascii")
        self.assertEqual((self.engine / entry["recordIndexPath"]).read_bytes(), expected_index)
        self.assertEqual(entry["recordIndexSha256"], hashlib.sha256(expected_index).hexdigest())
        self.assertEqual(list(M.iter_nap_development_texts(result, self.policy, brain=self.brain)), list(texts))
        self.assertEqual(Path(sources[0]["path"]).read_bytes(), original)
        self.assert_no_pending()

    def test_snapshot_inventory_includes_manifest_source_and_record_index(self):
        result = self.register()
        files = M.nap_development_snapshot_files(self.engine)
        entry = result["files"][0]
        self.assertEqual(set(files), {M.MANIFEST_PATH, entry["path"], entry["recordIndexPath"]})
        self.assertTrue(all(path.is_file() for path in files.values()))

    def test_registration_and_reopen_refuse_an_embedded_forgotten_span(self):
        omitted = "forgotten exact record 🌿"
        text = f"Earlier notes said **{omitted}** with more context."
        registration = self.register((text,))
        fence = {"selected": [{"id": "older", "logicalId": "older", "sha256": digest(omitted),
            "spans": [{"start": 0, "end": len(omitted), "textSha256": digest(omitted)}]}]}
        manifest = self.engine / M.MANIFEST_PATH
        stable = manifest.read_bytes()
        with patch.object(U, "require_brain_source_fence", return_value=fence):
            with self.assertRaisesRegex(ValueError, "forgetting request"):
                self.loaded()
            with self.assertRaisesRegex(ValueError, "forgetting request"):
                self.register((text,))
        self.assertEqual(manifest.read_bytes(), stable)
        self.assertEqual(self.loaded(), registration)
        self.assert_no_pending()

    def test_absent_registration_has_empty_snapshot_but_no_learning_fallback(self):
        self.assertEqual(M.nap_development_snapshot_files(self.engine), {})
        with self.assertRaisesRegex(ValueError, "registration"):
            self.loaded()

    def test_json_encoding_changes_cannot_hide_overlap_with_any_final_category(self):
        for text in ("final token target", "final tool context", "final image condition"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "overlaps final"):
                M.register_nap_development(self.brain, self.source(raw=(
                    '\n { "text" : ' + json.dumps(text) + ' }\n').encode("utf-8"), records=1))
        self.assertIsNone(self.brain.nap_development_registration)
        self.assertEqual(list((self.engine / "evaluation/nap-data").iterdir()), [])
        self.assert_no_pending()

    def test_identical_final_file_is_rejected_before_decode(self):
        with self.assertRaisesRegex(ValueError, "source overlaps final"):
            M.register_nap_development(self.brain, [{"path": str(self.root / "final-token.jsonl"), "records": 1}])
        self.assert_no_pending()

    def test_training_and_generated_practice_overlap_rejected_at_registration_and_iteration(self):
        with self.assertRaisesRegex(ValueError, "training or generated"):
            self.register(excluded_text_sha256={digest("development first")})
        result = self.register()
        iterator = M.iter_nap_development_texts(result, self.policy, brain=self.brain,
            excluded_text_sha256={digest("development second")})
        with self.assertRaisesRegex(ValueError, "training or generated"):
            next(iterator)  # Entire manifest preflight rejects before the first yield.
        self.assert_no_pending()

    def test_source_exclusions_checked_when_registering_and_again_before_use(self):
        forbidden = digest("development first")
        def reject(brain, *, hashes, **kwargs):
            self.assertIs(brain, self.brain)
            if forbidden in hashes:
                raise RuntimeError("explicitly forgotten source")
        with patch.object(U, "reject_source", side_effect=reject), self.assertRaisesRegex(RuntimeError, "forgotten"):
            self.register()
        result = self.register()
        with patch.object(U, "reject_source", side_effect=reject), self.assertRaisesRegex(RuntimeError, "forgotten"):
            list(M.iter_nap_development_texts(result, self.policy, brain=self.brain))
        self.assert_no_pending()

    def test_counts_are_exact_blank_lines_do_not_count(self):
        raw = b'\n{"text":"first"}\n \t\n{"text":"second"}\n'
        for count in (1, 3):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "record count"):
                M.register_nap_development(self.brain, self.source(raw=raw, records=count))
        result = M.register_nap_development(self.brain, self.source(raw=raw, records=2))
        self.assertEqual(result["examples"], 2)
        self.assert_no_pending()

    def test_malformed_records_are_not_normalized_skipped_or_truncated(self):
        for raw in (b'{"text":"x","text":"y"}\n', b'{"text":"x","extra":1}\n', b'{"text":5}\n',
                    b'{"text":""}\n', b'{"text":"\\u0000"}\n', b'{"text":"\\ud800"}\n',
                    b'{"text":"\xff"}\n', b'{"text":NaN}\n', b'bad json\n'):
            with self.subTest(raw=raw), self.assertRaises((ValueError, UnicodeError)):
                M.register_nap_development(self.brain, self.source(raw=raw, records=1))
        self.assertEqual(list((self.engine / "evaluation/nap-data").iterdir()), [])
        self.assert_no_pending()

    def test_large_record_is_measured_and_admitted_whole_without_size_cap(self):
        value = "large literal " + "a" * (M._BLOCK * 3)
        result = self.register((value,))
        self.assertEqual(list(M.iter_nap_development_texts(result, self.policy, brain=self.brain)), [value])
        self.assertTrue(any(count > len(value) * 16 and "record decode" in purpose for count, purpose in self.policy.readings))
        self.assert_no_pending()

    def test_ram_denial_before_large_decode_preserves_source_and_prior_registration(self):
        prior = self.register()
        before_files = set((self.engine / "evaluation/nap-data").iterdir())
        declarations = self.source(("x" * (M._BLOCK * 3),))
        original = Path(declarations[0]["path"]).read_bytes()
        self.policy.ram = 1 << 20
        with self.assertRaises(Q.SharedQuotaPause):
            M.register_nap_development(self.brain, declarations)
        self.assertEqual(Path(declarations[0]["path"]).read_bytes(), original)
        self.assertEqual(set((self.engine / "evaluation/nap-data").iterdir()), before_files)
        self.assertEqual(self.loaded()["developmentSha256"], prior["developmentSha256"])
        self.assert_no_pending()

    def test_cancel_and_disk_denial_leave_no_new_owned_files_or_pending_credit(self):
        baseline = self.policy.ledger.status()["physicalSpillUsageBytes"]
        with self.assertRaises(InterruptedError):
            self.register(cancelled=lambda: True)
        self.policy.ledger.register_owner("nap-component", baseline, self.policy.ram)
        with self.assertRaises(Q.SharedQuotaPause):
            self.register()
        self.assertEqual(list((self.engine / "evaluation/nap-data").iterdir()), [])
        self.assert_no_pending()

    def test_precommit_failure_restores_previous_registration_exactly(self):
        before = self.register()
        manifest = self.engine / M.MANIFEST_PATH
        old_bytes, old_files = manifest.read_bytes(), set((self.engine / "evaluation/nap-data").iterdir())
        self.brain.save = lambda: (_ for _ in ()).throw(RuntimeError("before commit"))
        with self.assertRaisesRegex(RuntimeError, "before commit"):
            self.register(("new source",))
        self.assertEqual(manifest.read_bytes(), old_bytes)
        self.assertEqual(set((self.engine / "evaluation/nap-data").iterdir()), old_files)
        self.assertEqual(self.loaded()["developmentSha256"], before["developmentSha256"])
        self.assert_no_pending()

    def test_postcommit_failure_does_not_delete_new_published_sources(self):
        before = self.register()
        def save_then_fail():
            self.normal_save()
            raise RuntimeError("after commit")
        self.brain.save = save_then_fail
        with self.assertRaisesRegex(RuntimeError, "after commit"):
            self.register(("new real source",))
        result = self.loaded()
        self.assertNotEqual(result["developmentSha256"], before["developmentSha256"])
        self.assertEqual(list(M.iter_nap_development_texts(result, self.policy, brain=self.brain)), ["new real source"])
        self.assert_no_pending()

    def test_source_index_and_manifest_tampering_are_rejected(self):
        result = self.register()
        for relative in (result["files"][0]["path"], result["files"][0]["recordIndexPath"], M.MANIFEST_PATH):
            path = self.engine / relative
            original = path.read_bytes()
            try:
                path.write_bytes(original + b" ")
                with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "hash changed"):
                    self.loaded()
            finally:
                path.write_bytes(original)

    def test_iteration_rejects_modified_manifest_or_wrong_brain(self):
        result = self.register()
        with self.assertRaisesRegex(ValueError, "stale or altered"):
            list(M.iter_nap_development_texts({**result, "examples": 999}, self.policy, brain=self.brain))
        with self.assertRaisesRegex(ValueError, "actual brain"):
            list(M.iter_nap_development_texts(result, self.policy))
        foreign = SimpleNamespace(engine_path=self.root, resource_policy=self.policy)
        with self.assertRaisesRegex(ValueError, "directory differ"):
            list(M.iter_nap_development_texts(result, self.policy, brain=foreign))

    def test_selected_and_owned_symlinks_are_rejected(self):
        declarations = self.source(("selected real source",))
        alias = self.root / "alias.jsonl"
        alias.symlink_to(declarations[0]["path"])
        with self.assertRaisesRegex(ValueError, "symlink"):
            M.register_nap_development(self.brain, [{"path": str(alias), "records": 1}])
        result = M.register_nap_development(self.brain, declarations)
        path = self.engine / result["files"][0]["recordIndexPath"]
        original = path.read_bytes()
        path.unlink()
        path.symlink_to(declarations[0]["path"])
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.loaded()
        path.unlink()
        path.write_bytes(original)

    def test_new_final_holdout_registration_invalidates_stale_disjointness_proof(self):
        self.register()
        old = self.brain.geometry_holdout_registration
        metadata = P.read_json(self.engine / "brain.json")
        # A differing pointer cannot be accepted as the old independently
        # checked final corpus; actual registrations are exercised in setUp.
        metadata["geometry_holdout_registration"] = {**old, "manifestSha256": "0" * 64}
        P.atomic_write_json(self.engine / "brain.json", metadata)
        with self.assertRaisesRegex(ValueError, "holdout manifest hash changed"):
            self.loaded()

    def test_owned_reference_traversal_and_wrong_registration_schema_are_rejected(self):
        for reference in ("../secret", "/absolute", "evaluation/nap-data/../secret", "evaluation/nap-data/a.jsonl"):
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, "owned generated"):
                M._owned(self.engine, reference)
        result = self.register()
        entry = result["files"][0]
        with self.assertRaisesRegex(ValueError, "declaration"):
            M._file_entry({**entry, "path": "evaluation/nap-data/../fake.jsonl",
                "recordIndexPath": "evaluation/nap-data/../fake.hashes"})
        metadata = P.read_json(self.engine / "brain.json")
        metadata["nap_development_registration"]["formatVersion"] = True
        P.atomic_write_json(self.engine / "brain.json", metadata)
        with self.assertRaisesRegex(ValueError, "registration"):
            self.loaded()

    def test_owned_copy_mutation_before_publication_is_not_installed(self):
        original_hash = M._hash_file
        changed = False
        def mutate_then_hash(path, policy=None, cancelled=None):
            nonlocal changed
            if not changed and Path(path).parent.name == "nap-data" and Path(path).suffix == ".jsonl":
                changed = True
                Path(path).write_bytes(b'{"text":"foreign bytes"}\n')
            return original_hash(path, policy, cancelled)
        with patch.object(M, "_hash_file", side_effect=mutate_then_hash), self.assertRaisesRegex(ValueError, "before publication"):
            self.register()
        self.assertTrue(changed)
        self.assertIsNone(P.read_json(self.engine / "brain.json").get("nap_development_registration"))
        self.assertEqual(list((self.engine / "evaluation/nap-data").iterdir()), [])
        self.assert_no_pending()


if __name__ == "__main__":
    unittest.main()
