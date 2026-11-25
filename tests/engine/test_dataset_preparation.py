"""Real parser/concurrency/lease checks; never import or construct a neural model."""
import ast
import errno
import hashlib
import importlib
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

PACKAGE = "omni_preparation_parser_fixture"
package = types.ModuleType(PACKAGE)
package.__path__ = [str((Path(__file__).resolve().parents[2] / "engine") / "omni_core")]
sys.modules.setdefault(PACKAGE, package)
datasets = importlib.import_module(PACKAGE + ".datasets")
prep = importlib.import_module(PACKAGE + ".dataset_preparation")
spools = importlib.import_module(PACKAGE + ".text_spool")
acceleration = importlib.import_module(PACKAGE + ".acceleration")


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def path(self, text, name="records.jsonl"):
        value = self.root / name
        value.write_text(text, encoding="utf-8")
        return value

    def stream(self, path, coverage, **kwargs):
        return prep.prepared_dataset_records(path, coverage=coverage, _resource_admission=lambda *_: None, **kwargs)

    def materialize(self, stream):
        result = []
        for record in stream:
            text = record.text if record.text_payload is None else "".join(piece for piece, _ in record.text_payload.windows())
            result.append((record.name, text, record.bytes_read, record.content_sha256, record.provenance))
        return result

    def assert_joined(self):
        self.assertFalse([thread.name for thread in threading.enumerate()
                          if thread.name == "omni-input-preparation" or thread.name.startswith("omni-jsonl-decode")])

    def test_acceleration_off_keeps_order_bytes_and_coverage_without_preparation(self):
        path = self.path('{"text":"first"}\n{invalid}\n' + json.dumps({'text': 'é' * (spools.INLINE_TEXT_BYTES + 1)}) + '\n')
        original, accelerated = datasets.DatasetCoverage(), datasets.DatasetCoverage()
        with prep.preparation_scope():
            expected = self.materialize(self.stream(path, accelerated))
        sentinel = AssertionError("Off must not start or probe optional preparation")
        with acceleration.acceleration_scope(False), prep.preparation_scope(), \
                patch.object(prep, "_PreparedRecords", side_effect=sentinel), \
                patch.object(prep, "_lease_links_available", side_effect=sentinel), \
                patch.object(datasets._plain_jsonl, "count_separators", side_effect=sentinel):
            actual = self.materialize(self.stream(path, original))
        self.assertEqual(actual, expected)
        self.assertEqual(original.as_dict(), accelerated.as_dict())
        self.assert_joined()

    def test_jsonl_frame_close_failure_still_joins_and_retires_pending_rows(self):
        path = self.path(''.join(json.dumps({'text': 'frame %d' % index}) + '\n' for index in range(8)))
        coverage = datasets.DatasetCoverage()
        stop = threading.Event()
        admission = prep._Admission(lambda *_: None, stop)
        original_frames, original_decode = prep._jsonl_frames, prep._decode_jsonl_frame
        original_pool = prep.ThreadPoolExecutor
        pools, joins, decoded = [], [], []
        loss = OSError("source frame close did not acknowledge")

        def frames(source):
            try:
                yield from original_frames(source)
            finally:
                raise loss

        def decode(*args):
            result = original_decode(*args)
            if result.lease is not None:
                decoded.append(result.lease)
            return result

        def pool(*args, **kwargs):
            actual = original_pool(*args, **kwargs)
            pools.append(actual)
            shutdown = actual.shutdown
            def join(*args, **kwargs):
                joins.append(kwargs.get("wait"))
                return shutdown(*args, **kwargs)
            actual.shutdown = join
            return actual

        with patch.object(prep, "_jsonl_frames", frames), patch.object(prep, "_decode_jsonl_frame", decode), \
                patch.object(prep, "ThreadPoolExecutor", pool):
            stream = prep.iter_parallel_jsonl(path, coverage, (2, admission))
            try:
                first = next(stream)
                self.assertEqual(first.name, path.name + "#line-1")
                with self.assertRaises(OSError) as caught:
                    stream.close()
                self.assertIs(caught.exception, loss)
                self.assertEqual(joins, [True])
                self.assertEqual(len(decoded), 2)
                self.assertTrue(all(value.record.text_payload is None for value in decoded))
                self.assertEqual(coverage.processed_records, 1)
                self.assert_joined()
            finally:
                try: stream.close()
                except OSError as error: self.assertIs(error, loss)
                for instance in pools:
                    original_pool.shutdown(instance, wait=True)
                for value in decoded:
                    value.close()

    def test_two_jsonl_decoders_overlap_but_coverage_and_writer_remain_ordered(self):
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        barrier, second_decoded = threading.Barrier(2, timeout=5), threading.Event()
        identities = set()
        original = datasets._iter_jsonl_stream

        def decode(*args, **kwargs):
            identities.add(threading.get_ident())
            barrier.wait()
            if kwargs["start_line"] == 0:
                self.assertTrue(second_decoded.wait(5))
            try:
                yield from original(*args, **kwargs)
            finally:
                if kwargs["start_line"] == 1:
                    second_decoded.set()

        coverage = datasets.DatasetCoverage()
        with patch.object(datasets, "_iter_jsonl_stream", side_effect=decode), prep.preparation_scope():
            records = self.stream(path, coverage)
            first = next(records)
            self.assertEqual(first.text, "first")
            self.assertEqual(len(identities), 2)
            self.assertEqual(coverage.processed_records, 1)
            self.assertEqual(coverage.completed_files, 0)
            # Simulate an independent writer-side rejection. Parsing the next
            # record must add its delta, not overwrite this classification.
            coverage.reject_processed("first", "synthetic learner rejection")
            self.assertEqual(next(records).text, "second")
            self.assertEqual((coverage.processed_records, coverage.rejected_records), (1, 1))
            self.assertEqual(list(records), [])
        self.assertEqual(coverage.discovered_records, 2)
        self.assertTrue(coverage.as_dict()["complete"])
        self.assertIn("synthetic learner rejection", str(coverage.errors))
        self.assert_joined()

    def test_all_format_pipeline_keeps_sealed_text_alive_after_parser_advances(self):
        path = self.path("placeholder", "source.txt")
        advanced, original_paths, original_inodes = threading.Event(), [], []
        text = "é" * 40000

        def leased(_path, coverage):
            builder = spools.TextBuilder()
            try:
                builder.write(text)
                payload = builder.finish()
                original_paths.append(payload.path)
                original_inodes.append(os.stat(payload.path).st_ino)
                yield datasets._payload_record(payload, "source.txt", len(text.encode()), coverage)
            finally:
                builder.close()
                advanced.set()
            yield datasets._record("tail", "source.txt", 4, coverage)

        coverage = datasets.DatasetCoverage()
        with patch.object(datasets, "_iter_text_path", side_effect=leased), prep.preparation_scope():
            records = self.stream(path, coverage)
            first = next(records)
            self.assertTrue(advanced.wait(5))
            self.assertFalse(Path(original_paths[0]).exists())
            retained = Path(first.text_payload.path)
            self.assertEqual(retained.stat().st_ino, original_inodes[0], "same-volume giant spool must not be copied")
            self.assertEqual("".join(piece for piece, _ in first.text_payload.windows()), text)
            self.assertEqual(coverage.processed_records, 1)
            self.assertEqual(next(records).text, "tail")
            self.assertFalse(retained.exists())
            list(records)
        self.assert_joined()

    def test_archive_binary_lease_retains_exact_bytes_until_consumed(self):
        path = self.root / "media.zip"
        payload = b"\x89PNG\r\n\x1a\n" + bytes(range(255))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("nested/image.png", payload)
            archive.writestr("tail.txt", "tail")
        coverage = datasets.DatasetCoverage()
        with prep.preparation_scope():
            records = self.stream(path, coverage)
            first = next(records)
            retained = Path(first.local_path)
            self.assertEqual(retained.read_bytes(), payload)
            self.assertEqual(first.content_sha256, hashlib.sha256(payload).hexdigest())
            self.assertEqual(first.name, "media.zip!nested/image.png")
            self.assertEqual(next(records).text, "tail")
            self.assertFalse(retained.exists())
            list(records)
        self.assertTrue(coverage.as_dict()["complete"])
        self.assert_joined()

    def test_typed_dialogue_never_uses_a_producer_sqlite_connection(self):
        human, answer = "Question " * 11000, "Answer é " * 11000
        path = self.path(json.dumps({"messages": [{"role": "user", "content": human}, {"role": "assistant", "content": answer}]}, ensure_ascii=False) + '\n{"text":"tail"}\n')
        coverage = datasets.DatasetCoverage()
        with prep.preparation_scope():
            records = self.stream(path, coverage)
            first = next(records)
            targets = first.text_payload.dialogue
            self.assertIsInstance(targets, prep._FrozenDialogue)
            self.assertFalse(hasattr(targets, "index"))
            self.assertEqual(targets.pair_count, 1)
            before, after = targets.pair(0)
            self.assertEqual("".join(piece for piece, _ in before.windows()), human.strip())
            self.assertEqual("".join(piece for piece, _ in after.windows()), answer.strip())
            index = Path(targets.index_path)
            self.assertTrue(index.exists())
            self.assertEqual(next(records).text, "tail")
            self.assertFalse(index.exists())
            list(records)
        self.assert_joined()

    def test_resource_refusal_uses_original_serial_records_without_skipping(self):
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        coverage = datasets.DatasetCoverage()
        with prep.preparation_scope():
            records = self.stream(path, coverage, reserve_preparation=lambda _bytes: None)
            self.assertFalse(hasattr(records, "worker"))
            self.assertEqual([row[1] for row in self.materialize(records)], ["first", "second"])
        self.assertTrue(coverage.as_dict()["complete"])
        self.assert_joined()

    def test_giant_jsonl_frame_is_not_copied_into_a_second_raw_record_spool(self):
        path = self.path(json.dumps({"text": "é" * 50000}) + "\n")
        created = []
        original = tempfile.mkstemp
        def tracked(*args, **kwargs):
            created.append(kwargs.get("prefix", ""))
            return original(*args, **kwargs)
        with patch.object(datasets.tempfile, "mkstemp", side_effect=tracked), prep.preparation_scope():
            result = self.materialize(self.stream(path, datasets.DatasetCoverage()))
        self.assertEqual(result[0][1], "é" * 50000)
        self.assertNotIn("omni-json-row-", created)
        self.assert_joined()

    def test_media_descriptor_keeps_original_source_directory_pair_hash_and_order(self):
        assets = self.root / "assets"
        assets.mkdir()
        payload = b"\x89PNG\r\n\x1a\n" + b"synthetic pixels not decoded"
        media_sha = hashlib.sha256(payload).hexdigest()
        (assets / (media_sha + ".png")).write_bytes(payload)
        # A giant typed descriptor must not be reparsed from the unread tail
        # of its borrowed frame after its one exact media record is yielded.
        condition = "literal synthetic image condition " * 3000
        descriptor = {"format": "omni-teacher-media-pair-1", "mediaPath": "assets/" + media_sha + ".png", "mediaSha256": media_sha,
                      "kind": "image", "mimeType": "image/png", "conditioningText": condition}
        path = self.path(json.dumps(descriptor) + '\n{"text":"tail"}\n')
        with prep.preparation_scope():
            records = self.stream(path, datasets.DatasetCoverage())
            record = next(records)
            self.assertEqual(record.name, "records.jsonl#line-1")
            self.assertEqual(Path(record.local_path).read_bytes(), payload)
            self.assertEqual(record.provenance["media_sha256"], media_sha)
            condition_sha = hashlib.sha256(condition.encode()).hexdigest()
            self.assertEqual(record.content_sha256, hashlib.sha256(bytes.fromhex(media_sha) + bytes.fromhex(condition_sha)).hexdigest())
            self.assertEqual(next(records).text, "tail")
            list(records)
        self.assert_joined()

    def test_preparation_ram_reservation_survives_until_workers_are_joined(self):
        events = []
        case = self
        class Reservation:
            def __enter__(self): events.append("enter"); return self
            def __exit__(self, *_): case.assert_joined(); events.append("release")
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        with prep.preparation_scope():
            records = self.stream(path, datasets.DatasetCoverage(), reserve_preparation=lambda count: events.append(count) or Reservation())
            next(records)
            self.assertEqual(events, [prep.PREPARATION_RAM_BYTES, "enter"])
        self.assertEqual(events, [prep.PREPARATION_RAM_BYTES, "enter", "release"])

    def test_cleanup_failure_does_not_strand_other_leases_or_ram_reservation(self):
        released = []
        class Reservation:
            def __enter__(self): return self
            def __exit__(self, *_): released.append(True)
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        with self.assertRaisesRegex(OSError, "synthetic close failure"):
            with prep.preparation_scope():
                records = self.stream(path, datasets.DatasetCoverage(), reserve_preparation=lambda _: Reservation())
                next(records)
                original = records.current.close
                def fail_once():
                    original()
                    raise OSError("synthetic close failure")
                records.current.close = fail_once
        self.assertEqual(released, [True])
        self.assertTrue(records.queue.empty())
        self.assert_joined()

    def test_framing_resource_failure_is_delivered_after_earlier_decoded_row(self):
        path = self.path('{"text":"first"}\n' + json.dumps({"text": "x" * 90000}) + "\n")
        coverage = datasets.DatasetCoverage()
        def admission(stage, *_):
            if stage == "independent JSONL frame":
                raise spools.DatasetResourcePause("synthetic disk refusal")
        with prep.preparation_scope():
            records = prep.prepared_dataset_records(path, coverage=coverage, _resource_admission=admission)
            self.assertEqual(next(records).text, "first")
            self.assertEqual(coverage.processed_records, 1)
            with self.assertRaisesRegex(spools.DatasetResourcePause, "disk refusal"):
                next(records)
        self.assertEqual(coverage.processed_records, 1)
        self.assertFalse(coverage.as_dict()["complete"])
        self.assert_joined()

    def test_decoder_failure_is_delivered_in_order_not_as_future_coverage(self):
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        coverage = datasets.DatasetCoverage()
        original = datasets._iter_jsonl_stream
        def decode(*args, **kwargs):
            if kwargs["start_line"] == 1:
                raise spools.DatasetResourcePause("synthetic second-row refusal")
            yield from original(*args, **kwargs)
        with patch.object(datasets, "_iter_jsonl_stream", side_effect=decode), prep.preparation_scope():
            records = self.stream(path, coverage)
            self.assertEqual(next(records).text, "first")
            with self.assertRaisesRegex(spools.DatasetResourcePause, "second-row"):
                next(records)
        self.assertEqual(coverage.discovered_records, 1)
        self.assert_joined()

    def test_exception_scope_joins_workers_and_cleans_queued_leases(self):
        path = self.path("\n".join(json.dumps({"text": "é" * 50000}) for _ in range(8)))
        directories = []
        original = tempfile.TemporaryDirectory
        def tracked(*args, **kwargs):
            directory = original(*args, **kwargs)
            directories.append(Path(directory.name))
            return directory
        @prep.managed_dataset_preparation
        def consumer():
            records = self.stream(path, datasets.DatasetCoverage())
            next(records)
            raise ValueError("synthetic writer failure")
        with patch.object(prep.tempfile, "TemporaryDirectory", side_effect=tracked):
            with self.assertRaisesRegex(ValueError, "writer failure"):
                consumer()
        self.assertTrue(directories)
        self.assertTrue(all(not directory.exists() for directory in directories))
        self.assert_joined()

    def test_stop_reaches_deep_discarded_json_scanner_before_record_delivery(self):
        path = self.path(json.dumps({"unused_metadata": "x" * 2000000, "text": "tail"}) + "\n")
        entered = threading.Event()
        original = spools.check_parser_cancellation
        calls = []
        def checkpoint():
            calls.append(threading.get_ident())
            entered.set()
            original()
        with patch.object(spools, "check_parser_cancellation", side_effect=checkpoint):
            with prep.preparation_scope():
                records = self.stream(path, datasets.DatasetCoverage())
                self.assertTrue(entered.wait(5))
                # No next()/record delivery is needed for Stop to reach the
                # bounded scanner, including its discard-only metadata pass.
        self.assertTrue(calls)
        self.assertTrue(records.closed)
        self.assert_joined()

    def test_unsupported_hardlink_uses_bounded_admitted_copy(self):
        calls = []
        builder = spools.TextBuilder(clean=True)
        with spools.parser_admission(lambda *_: None):
            builder.write("  " + "é" * 50000 + "  ")
            payload = builder.finish()
        record = datasets.DatasetRecord("", "source", payload.bytes, text_payload=payload)
        with patch.object(prep.os, "link", side_effect=OSError(errno.EXDEV, "synthetic other filesystem")), \
             patch.object(prep, "COPY_BLOCK_BYTES", 31), spools.parser_admission(lambda stage, ram, disk: calls.append((stage, ram, disk))):
            owned = prep._OwnedRecord(record)
        builder.close()
        try:
            self.assertEqual("".join(piece for piece, _ in owned.record.text_payload.windows()), "é" * 50000)
            copies = [disk for stage, _, disk in calls if stage == "prepared exact snapshot"]
            self.assertTrue(copies)
            self.assertLessEqual(max(copies), 31)
        finally:
            owned.close()

    def test_external_media_snapshot_is_hash_bound_and_not_an_alias(self):
        source = self.root / "external.png"
        source.write_bytes(b"first exact bytes")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        record = datasets.DatasetRecord("", "external", 17, kind="image", local_path=str(source), content_sha256=digest)
        with spools.parser_admission(lambda *_: None):
            owned = prep._OwnedRecord(record)
        source.write_bytes(b"changed external bytes")
        try:
            self.assertEqual(Path(owned.record.local_path).read_bytes(), b"first exact bytes")
            self.assertEqual(owned.record.content_sha256, digest)
        finally:
            owned.close()
        with spools.parser_admission(lambda *_: None), self.assertRaisesRegex(prep.DatasetPreparationFailure, "exact content hash"):
            prep._OwnedRecord(record)

    def test_no_hardlinks_falls_back_to_serial_without_copying_giant_records(self):
        path = self.path(json.dumps({"text": "é" * 50000}) + "\n")
        coverage = datasets.DatasetCoverage()
        with patch.object(prep.os, "link", side_effect=OSError(errno.EPERM, "synthetic no links")), prep.preparation_scope():
            records = self.stream(path, coverage)
            self.assertFalse(hasattr(records, "worker"))
            self.assertEqual(self.materialize(records)[0][1], "é" * 50000)
        self.assertTrue(coverage.as_dict()["complete"])
        self.assert_joined()

    def test_preparation_metadata_disk_refusal_falls_back_before_reading_source(self):
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        coverage = datasets.DatasetCoverage()
        def admission(stage, *_):
            if stage == "input lease capability metadata":
                raise spools.DatasetResourcePause("synthetic metadata reserve refusal")
        with prep.preparation_scope():
            records = prep.prepared_dataset_records(path, coverage=coverage, _resource_admission=admission)
            self.assertFalse(hasattr(records, "worker"))
            self.assertEqual(coverage.discovered_records, 0)
            self.assertEqual([row[1] for row in self.materialize(records)], ["first", "second"])
        self.assertTrue(coverage.as_dict()["complete"])
        self.assert_joined()

    def test_lone_external_binary_does_not_copy_a_whole_file_for_no_read_ahead(self):
        path = self.root / "one.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\nexact synthetic media")
        with prep.preparation_scope():
            records = self.stream(path, datasets.DatasetCoverage())
            self.assertFalse(hasattr(records, "worker"))
            self.assertEqual(Path(next(records).local_path), path.resolve())
        self.assert_joined()

    def test_handoff_integrity_failure_is_not_reclassified_as_rejected_source_data(self):
        path = self.path('{"text":"first"}\n{"text":"second"}\n')
        coverage = datasets.DatasetCoverage()
        original = prep._OwnedRecord
        def retain(record):
            if record.text == "second":
                raise prep.DatasetPreparationFailure("synthetic immutable identity mismatch")
            return original(record)
        with patch.object(prep, "_OwnedRecord", side_effect=retain), prep.preparation_scope():
            records = self.stream(path, coverage)
            self.assertEqual(next(records).text, "first")
            with self.assertRaisesRegex(prep.DatasetPreparationFailure, "identity mismatch"):
                next(records)
        self.assertEqual((coverage.processed_records, coverage.rejected_records), (1, 0))
        self.assertFalse(coverage.as_dict()["complete"])
        self.assert_joined()

    def test_nested_manifest_preparation_failure_remains_a_pause_not_a_rejected_shard(self):
        rows = self.path('{"text":"first"}\n{"text":"second"}\n')
        manifest = self.path(json.dumps({"data_files": [rows.name]}), "source.dataset.json")
        coverage = datasets.DatasetCoverage()
        original = prep._OwnedRecord
        def retain(record):
            if record.text == "second":
                raise prep.DatasetPreparationFailure("synthetic nested handoff failure")
            return original(record)
        with patch.object(prep, "_OwnedRecord", side_effect=retain), prep.preparation_scope():
            records = self.stream(manifest, coverage)
            self.assertEqual(next(records).text, "first")
            with self.assertRaisesRegex(prep.DatasetPreparationFailure, "nested handoff"):
                next(records)
        self.assertEqual(coverage.rejected_files, 0)
        self.assertEqual(coverage.rejected_records, 0)
        self.assert_joined()

    def test_serial_parallel_identity_and_coverage_match_including_rejections_and_bom(self):
        path = self.path('\ufeff{"text":"first"}\n\nnot-json\n{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}\n\ufeff{"text":"later BOM remains invalid"}\n{"text":"tail"}\n')
        serial, parallel = datasets.DatasetCoverage(), datasets.DatasetCoverage()
        with spools.parser_admission(lambda *_: None):
            expected = self.materialize(datasets.iter_dataset_records(path, coverage=serial))
        with prep.preparation_scope():
            actual = self.materialize(self.stream(path, parallel))
        self.assertEqual(actual, expected)
        self.assertEqual(parallel.as_dict(), serial.as_dict())
        self.assert_joined()

    def test_ingest_hook_is_scoped_without_moving_any_neural_work_to_preparation(self):
        source = ((Path(__file__).resolve().parents[2] / "engine") / "omni_core" / "brain.py").read_text(encoding="utf-8")
        cls = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "ingest")
        self.assertIn("managed_dataset_preparation", [ast.unparse(value) for value in method.decorator_list])
        self.assertEqual(sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "prepared_dataset_records" for node in ast.walk(method)), 1)
        helper = Path(prep.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import torch", helper)
        self.assertNotIn("._train_media(", helper)
        self.assertNotIn(".learn_experience(", helper)
        admission = next(node for node in method.body if isinstance(node, ast.FunctionDef) and node.name == "admit_dataset_parser")
        reservation = next(node for node in method.body if isinstance(node, ast.FunctionDef) and node.name == "reserve_dataset_preparation")
        self.assertNotIn("self.", ast.unparse(admission))
        self.assertNotIn("self.", ast.unparse(reservation))
        self.assertIn("reading_provider", ast.unparse(reservation))


if __name__ == "__main__":
    unittest.main()
