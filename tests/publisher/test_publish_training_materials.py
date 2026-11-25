"""Executable publisher contracts using tiny generated files, no brain/runtime.

Run: python3 -m unittest discover -s tests/publisher -p test_publish_training_materials.py
"""
from __future__ import annotations

from contextlib import redirect_stdout
import dataclasses
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlparse
import zipfile


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "publish-training-materials.py"
SPEC = importlib.util.spec_from_file_location("training_material_publisher", SCRIPT)
publisher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = publisher
SPEC.loader.exec_module(publisher)


class CountingStore(publisher.LocalStore):
    def __init__(self, path):
        super().__init__(path)
        self.uploads = []
        self.fail_part = None

    def put(self, path, name, size, sha256):
        if name == self.fail_part:
            raise publisher.PublishError("Simulated transport interruption")
        if not (self.path / name).exists():
            self.uploads.append(name)
        super().put(path, name, size, sha256)


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-publisher-contract-")
        self.base = Path(self.temporary.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.staging = publisher.Staging(self.base / "staging", publisher.REPOSITORY, publisher.RELEASE_TAG)
        self.store = CountingStore(self.base / "published")
        self.collection = publisher.COLLECTIONS[0]
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()

    def tearDown(self):
        self.stdout.__exit__(None, None, None)
        self.temporary.cleanup()

    def source_jsonl(self, rows=30):
        data = b"".join(publisher.canonical_bytes({"text": f"record {index}", "metadata": {"license": "fixture", "index": index}}) for index in range(rows))
        (self.source / "00.jsonl").write_bytes(data)
        return data

    def build(self, tier="large", part_bytes=127, collection=None, staging=None, store=None):
        return publisher.build_tier(self.source, collection or self.collection, tier,
                                    staging or self.staging, store or self.store, part_bytes, 0)

    def archive(self, receipt):
        data = b"".join((self.store.path / part["filename"]).read_bytes() for part in receipt["parts"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), receipt["tier"]["archive"]["sha256"])
        return zipfile.ZipFile(io.BytesIO(data))

    def test_complete_archive_round_trip_preserves_original_bytes_and_names(self):
        original = self.source_jsonl()
        receipt = self.build()
        self.assertEqual(receipt["status"], "complete")
        self.assertGreater(len(receipt["parts"]), 1)
        self.assertTrue(all(0 < part["bytes"] <= 127 for part in receipt["parts"]))
        for part in receipt["parts"]:
            self.assertEqual(publisher.digest_file(self.store.path / part["filename"]), (part["bytes"], part["sha256"]))
        with self.archive(receipt) as archive:
            self.assertEqual(archive.read("00.jsonl"), original)
            self.assertTrue(all(info.compress_type == zipfile.ZIP_DEFLATED for info in archive.infolist()))
            self.assertTrue(all(info.date_time == publisher.FIXED_ZIP_DATE for info in archive.infolist()))
            self.assertEqual(sum(info.file_size for info in archive.infolist()), receipt["tier"]["expandedBytes"])
            self.assertEqual(len(archive.infolist()), receipt["tier"]["fileCount"])
            provenance = json.loads(archive.read("train-00/OMNI-SOURCE.json"))
            self.assertEqual(provenance["files"][0]["sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual((self.source / "00.jsonl").read_bytes(), original)
        self.assertEqual(list(self.staging.new_session().glob("*.part*")), [])

    def test_prefix_is_complete_records_with_verbatim_jsonl_and_original_card(self):
        folder = self.source / "tinystories"
        folder.mkdir()
        original = b"".join(json.dumps({"text": f"record {i}", "id": i, "license": "original"}, ensure_ascii=False).encode() + b"\r\n" for i in range(1004))
        (folder / "train.jsonl").write_bytes(original)
        card = b"Original fixture card\nlicense: fixture\n"
        (folder / "README.md").write_bytes(card)
        collection = publisher.COLLECTIONS[2]
        receipt = self.build(tier="small", part_bytes=512, collection=collection)
        with self.archive(receipt) as archive:
            sample = archive.read("tinystories/samples/small.jsonl")
            self.assertEqual(sample, b"".join(original.splitlines(keepends=True)[:1000]))
            self.assertEqual(archive.read("tinystories/README.md"), card)
            self.assertNotIn("tinystories/train.jsonl", archive.namelist())
            self.assertIn("prefix sample", receipt["tier"]["detail"])

    def test_optional_parquet_sampling_reads_rows_without_loading_model(self):
        try:
            import pyarrow as arrow
            import pyarrow.parquet as parquet
        except ImportError:
            self.skipTest("pyarrow optional dependency unavailable")
        folder = self.source / "tinystories"
        folder.mkdir()
        parquet.write_table(arrow.table({"text": [f"row {i}" for i in range(1003)], "source_url": ["https://example.invalid/fixture"] * 1003}), folder / "train.parquet")
        receipt = self.build(tier="small", part_bytes=512, collection=publisher.COLLECTIONS[2])
        with self.archive(receipt) as archive:
            rows = [json.loads(line) for line in archive.read("tinystories/samples/small.jsonl").splitlines()]
        self.assertEqual(len(rows), 1000)
        self.assertEqual(rows[-1]["text"], "row 999")
        self.assertTrue(all(row["source_url"] == "https://example.invalid/fixture" for row in rows))

    def test_excluded_folders_and_files_are_not_archived(self):
        folder = self.source / "tinystories"
        folder.mkdir()
        (folder / "train.jsonl").write_bytes(b'{"text":"fixture"}\n')
        for name in ("teachers", "tools", ".cache", ".git"):
            (folder / name).mkdir()
            (folder / name / "private.bin").write_bytes(b"excluded")
        (folder / ".DS_Store").write_bytes(b"excluded")
        files = publisher.source_files(self.source, publisher.COLLECTIONS[2])
        self.assertEqual([source.name for source in files], ["tinystories/train.jsonl"])

    def test_symlinks_and_traversal_are_rejected(self):
        actual = self.base / "outside.jsonl"
        actual.write_bytes(b"{}\n")
        (self.source / "00.jsonl").symlink_to(actual)
        with self.assertRaisesRegex(publisher.PublishError, "symbolic link"):
            publisher.source_files(self.source, self.collection)
        for name in ("../escape", "/absolute", "a/../../b", "a\\b", "a//b"):
            with self.assertRaises(publisher.PublishError):
                publisher.safe_name(name)

    def test_metadata_only_collection_cannot_be_published_as_training(self):
        with self.assertRaisesRegex(publisher.PublishError, "not source code or training text"):
            self.build(collection=publisher.COLLECTIONS[3])
        with self.assertRaisesRegex(publisher.PublishError, "not source code or training text"):
            publisher.main(["--source-root", str(self.source), "--collection", "python-edu", "--list"])
        self.assertNotIn("python-edu", [item.id for item in publisher.TRAINABLE_COLLECTIONS])

    def test_interruption_retains_failed_part_and_resume_does_not_duplicate(self):
        original = self.source_jsonl(100)
        self.store.fail_part = "train-00-large.zip.part00002"
        with self.assertRaisesRegex(publisher.PublishError, "transport interruption"):
            self.build()
        failed = self.staging.new_session() / self.store.fail_part
        self.assertTrue(failed.is_file())
        receipt = json.loads((self.staging.receipts / "train-00-large.json").read_text())
        self.assertEqual(receipt["status"], "in-progress")
        self.assertEqual(len(receipt["parts"]), 1)
        self.store.fail_part = None
        resumed_staging = publisher.Staging(self.base / "staging", publisher.REPOSITORY, publisher.RELEASE_TAG)
        complete = self.build(staging=resumed_staging)
        self.assertEqual(complete["status"], "complete")
        self.assertEqual(self.store.uploads.count("train-00-large.zip.part00001"), 1)
        self.assertTrue(failed.exists(), "unacknowledged prior temporary evidence is preserved")
        self.assertEqual((self.source / "00.jsonl").read_bytes(), original)
        with self.archive(complete) as archive:
            self.assertEqual(archive.read("00.jsonl"), original)

    def test_complete_receipt_skips_recompression_but_checks_remote_bytes(self):
        self.source_jsonl()
        first = self.build()
        with patch.object(publisher, "write_archive", side_effect=AssertionError("must not recompress")):
            self.assertEqual(self.build(), first)
        (self.store.path / first["parts"][0]["filename"]).write_bytes(b"changed")
        with self.assertRaisesRegex(publisher.PublishError, "differs"):
            self.build()

    def test_source_changes_cannot_replace_existing_release_assets(self):
        self.source_jsonl()
        self.build()
        with (self.source / "00.jsonl").open("ab") as handle:
            handle.write(b'{"text":"new"}\n')
        with self.assertRaisesRegex(publisher.PublishError, "Source or encoder changed"):
            self.build()

    def test_identical_source_produces_identical_archive_in_fresh_staging(self):
        self.source_jsonl()
        first = self.build()
        second_staging = publisher.Staging(self.base / "other-staging", publisher.REPOSITORY, publisher.RELEASE_TAG)
        second = self.build(staging=second_staging)
        self.assertEqual(first["tier"]["archive"], second["tier"]["archive"])

    def test_low_disk_space_stops_before_writing_a_part(self):
        self.source_jsonl()
        with patch.object(publisher.shutil, "disk_usage", return_value=type("Disk", (), {"free": 1})()):
            with self.assertRaisesRegex(publisher.PublishError, "Not enough staging space"):
                self.build()
        self.assertEqual(self.store.uploads, [])
        self.assertEqual(list(self.staging.path.glob("owned-parts-*")), [])

    def test_malformed_sample_never_becomes_an_available_tier(self):
        (self.source / "00.jsonl").write_bytes(b'{"text":"fine"}\nnot-json\n')
        with self.assertRaisesRegex(publisher.PublishError, "Invalid JSONL"):
            self.build(tier="small")
        self.assertEqual(publisher.catalog_from_receipts(self.staging)["materials"], [])

    def test_catalog_only_contains_completed_tiers_and_advances_monotonically(self):
        self.source_jsonl()
        self.build(tier="small")
        first = publisher.publish_catalog(self.staging, self.store)
        self.assertEqual([tier["id"] for tier in first["materials"][0]["tiers"]], ["small"])
        self.build(tier="medium")
        second = publisher.publish_catalog(self.staging, self.store)
        self.assertEqual([tier["id"] for tier in second["materials"][0]["tiers"]], ["small", "medium"])
        publisher.assert_catalog_extension(first, second)
        with self.assertRaisesRegex(publisher.PublishError, "only add"):
            publisher.assert_catalog_extension(second, first)
        mutated = json.loads(json.dumps(second))
        mutated["materials"][0]["tiers"][0]["archive"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(publisher.PublishError, "only add"):
            publisher.assert_catalog_extension(second, mutated)
        self.assertEqual(json.loads((self.store.path / "catalog.json").read_text()), second)
        self.assertEqual(len(list(self.store.path.glob("catalog-*.json"))), 2)
        for material in second["materials"]:
            for tier in material["tiers"]:
                self.assertEqual(tier["downloadBytes"], sum(part["bytes"] for part in tier["archive"]["parts"]))
                self.assertTrue(all(urlparse(part["url"]).netloc == "github.com" for part in tier["archive"]["parts"]))

    def test_dry_run_never_calls_github_or_creates_requested_staging(self):
        self.source_jsonl()
        nonexistent = self.base / "no-staging"
        with patch.object(publisher, "GitHubStore", side_effect=AssertionError("No network in dry run")):
            self.assertEqual(publisher.main(["--source-root", str(self.source), "--collection", "train-00", "--staging", str(nonexistent), "--dry-run"]), 0)
        self.assertFalse(nonexistent.exists())

    def test_staging_and_source_output_overlap_are_rejected(self):
        self.source_jsonl()
        with self.assertRaisesRegex(publisher.PublishError, "outside the source"):
            publisher.main(["--source-root", str(self.source), "--collection", "train-00", "--staging", str(self.source / "staging"), "--output-dir", str(self.base / "output")])
        with self.assertRaisesRegex(publisher.PublishError, "separate from the source"):
            publisher.main(["--source-root", str(self.source), "--collection", "train-00", "--staging", str(self.base / "okay"), "--output-dir", str(self.source / "output")])

    def test_only_owned_acknowledged_parts_can_be_deleted(self):
        other = self.base / "unrelated.txt"
        other.write_text("retain")
        with self.assertRaisesRegex(publisher.PublishError, "unowned"):
            self.staging.remove_acknowledged(other)
        self.assertEqual(other.read_text(), "retain")


class GitHubReceiptTests(unittest.TestCase):
    def github(self):
        store = object.__new__(publisher.GitHubStore)
        store.repository = publisher.REPOSITORY
        store.tag = publisher.RELEASE_TAG
        store.release_id = 1
        store.assets = {}
        return store

    def test_draft_by_tag_404_reuses_exact_tag_in_authenticated_paginated_list(self):
        missing = publisher.subprocess.CalledProcessError(1, "gh", stderr="gh: Not Found (HTTP 404)")
        other = {"id": 5, "tag_name": "unrelated-release", "draft": True}
        target = {"id": 42, "tag_name": publisher.RELEASE_TAG, "draft": True}
        with patch.object(publisher.GitHubStore, "call_json", side_effect=[missing, [[other], [target]], [[]]]) as reads, \
                patch.object(publisher.GitHubStore, "run", side_effect=AssertionError("must reuse existing draft")):
            store = publisher.GitHubStore(publisher.REPOSITORY, publisher.RELEASE_TAG)
        self.assertEqual(store.release_id, 42)
        self.assertIn("releases?per_page=100", reads.call_args_list[1].args[0][1])
        self.assertIn("--paginate", reads.call_args_list[1].args[0])
        self.assertIn("releases/42/assets?per_page=100", reads.call_args_list[2].args[0][1])

    def test_new_draft_is_created_once_then_resolved_by_authenticated_list(self):
        missing = publisher.subprocess.CalledProcessError(1, "gh", stderr="HTTP 404")
        other = {"id": 5, "tag_name": "unrelated-release", "draft": True}
        target = {"id": 43, "tag_name": publisher.RELEASE_TAG, "draft": True}
        with patch.object(publisher.GitHubStore, "call_json", side_effect=[missing, [[other]], [[other], [target]], [[]]]) as reads, \
                patch.object(publisher.GitHubStore, "run") as writes:
            store = publisher.GitHubStore(publisher.REPOSITORY, publisher.RELEASE_TAG)
        self.assertEqual(store.release_id, 43)
        writes.assert_called_once()
        self.assertEqual(writes.call_args.args[0][:3], ["release", "create", publisher.RELEASE_TAG])
        self.assertIn("--draft", writes.call_args.args[0])
        self.assertEqual(sum("/releases/tags/" in call.args[0][1] for call in reads.call_args_list), 1)

    def test_ambiguous_exact_tag_drafts_are_not_modified(self):
        missing = publisher.subprocess.CalledProcessError(1, "gh", stderr="HTTP 404")
        matches = [{"id": 42, "tag_name": publisher.RELEASE_TAG}, {"id": 43, "tag_name": publisher.RELEASE_TAG}]
        with patch.object(publisher.GitHubStore, "call_json", side_effect=[missing, [matches]]), \
                patch.object(publisher.GitHubStore, "run", side_effect=AssertionError("must not mutate ambiguous releases")):
            with self.assertRaisesRegex(publisher.PublishError, "Multiple releases"):
                publisher.GitHubStore(publisher.REPOSITORY, publisher.RELEASE_TAG)

    def test_existing_matching_asset_avoids_upload(self):
        store = self.github()
        store.assets["part"] = {"size": 3, "state": "uploaded", "digest": "sha256:" + "a" * 64}
        with patch.object(store, "run", side_effect=AssertionError("must not upload")):
            store.put(Path("part"), "part", 3, "a" * 64)

    def test_unknown_upload_outcome_recovers_only_exact_remote_hash(self):
        store = self.github()
        def refresh():
            store.assets["part"] = {"size": 3, "state": "uploaded", "digest": "sha256:" + "a" * 64}
        with patch.object(store, "run", side_effect=publisher.subprocess.CalledProcessError(1, "gh")), patch.object(store, "refresh", side_effect=refresh):
            store.put(Path("part"), "part", 3, "a" * 64)
        store.assets["part"]["digest"] = "sha256:" + "b" * 64
        with self.assertRaisesRegex(publisher.PublishError, "different hash"):
            store.put(Path("part"), "part", 3, "a" * 64)

    def test_asset_without_server_digest_is_stream_verified(self):
        store = self.github()
        store.assets["part"] = {"name": "part", "id": 9, "size": 3, "state": "uploaded"}
        with patch.object(store, "downloaded_digest", return_value=(3, "a" * 64)) as downloaded:
            self.assertTrue(store.verify("part", 3, "a" * 64))
            downloaded.assert_called_once()


if __name__ == "__main__":
    unittest.main()
