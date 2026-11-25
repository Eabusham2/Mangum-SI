"""Real bounded dataset parsers only: no neural package initializer or model."""
import importlib
import gzip
import io
import sqlite3
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

# A parser-only package namespace deliberately avoids omni_core.__init__,
# which imports the model. Relative parser imports still use real source.
PACKAGE = "omni_archive_parser_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str((Path(__file__).resolve().parents[2] / "engine") / "omni_core")]
sys.modules.setdefault(PACKAGE, package)
datasets = importlib.import_module(PACKAGE + ".datasets")


class NestedDatasetArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def archive(self, name, members):
        path = self.root / name
        if name.endswith(".zip"):
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as output:
                for member, payload in members:
                    output.writestr(member, payload)
        else:
            with tarfile.open(path, "w") as output:
                for member, payload in members:
                    row = tarfile.TarInfo(member)
                    row.size = len(payload)
                    output.addfile(row, io.BytesIO(payload))
        return path

    def read(self, path, admission=None):
        coverage = datasets.DatasetCoverage()
        result = []
        for record in datasets.iter_dataset_records(path, coverage=coverage, _resource_admission=admission):
            text = record.text if record.text_payload is None else "".join(piece for piece, _ in record.text_payload.windows())
            result.append((record.name, text, record.provenance))
        return result, coverage

    def test_parquet_and_arrow_in_zip_and_tar_reach_real_streaming_parsers(self):
        import pyarrow as arrow
        import pyarrow.parquet as parquet
        import pyarrow.ipc as ipc
        table = arrow.table({"text": ["first record", "second record", "final record"]})
        columnar = self.root / "records.parquet"
        parquet.write_table(table, columnar, row_group_size=1)
        ipc_path = self.root / "records.arrow"
        with ipc.new_file(ipc_path, table.schema) as writer:
            writer.write_table(table, max_chunksize=1)
        for suffix in ("zip", "tar"):
            path = self.archive("bundle." + suffix, [("a/records.parquet", columnar.read_bytes()),
                ("b/records.arrow", ipc_path.read_bytes())])
            rows, state = self.read(path)
            self.assertEqual([row[1] for row in rows], ["first record", "second record", "final record"] * 2)
            self.assertTrue(state.as_dict()["complete"])
            self.assertEqual(state.discovered_files, 3)
            self.assertEqual(state.completed_files, 3)
            self.assertEqual(state.processed_records, 6)
            self.assertTrue(all(row[0].startswith("bundle." + suffix + "!") for row in rows))
            self.assertEqual(rows, self.read(path)[0], "random spool names cannot alter restart identities")

    def test_nested_sqlite_keeps_snapshot_identity_and_full_rows(self):
        database = self.root / "rows.sqlite"
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE records(text TEXT)")
            connection.executemany("INSERT INTO records VALUES (?)", [("one",), ("two",)])
        path = self.archive("database.zip", [("nested/rows.sqlite", database.read_bytes())])
        rows, state = self.read(path)
        self.assertEqual([row[1] for row in rows], ["one", "two"])
        self.assertEqual([row[0] for row in rows], ["database.zip!nested/rows.sqlite#records-1", "database.zip!nested/rows.sqlite#records-2"])
        self.assertTrue(all(len(row[2]["sqlite_snapshot_sha256"]) == 64 for row in rows))
        self.assertTrue(state.as_dict()["complete"])

    def test_compressed_binary_dataset_is_not_decoded_as_replacement_text(self):
        import pyarrow as arrow
        import pyarrow.parquet as parquet
        source = self.root / "compressed.parquet"
        parquet.write_table(arrow.table({"text": ["real row", "last row"]}), source)
        path = self.root / "compressed.parquet.gz"
        path.write_bytes(gzip.compress(source.read_bytes()))
        rows, state = self.read(path)
        self.assertEqual([row[1] for row in rows], ["real row", "last row"])
        self.assertTrue(all(row[0].startswith("compressed.parquet.gz!compressed.parquet#") for row in rows))
        self.assertTrue(state.as_dict()["complete"])

    def test_nested_archive_leases_media_until_consumer_closes(self):
        inner = self.archive("inside.zip", [("source.txt", b"all text"), ("photo.png", b"fake media bytes")])
        outer = self.archive("outer.tar", [("folder/inside.zip", inner.read_bytes())])
        iterator = datasets.iter_dataset_records(outer)
        text = next(iterator)
        self.assertEqual(text.name, "outer.tar!folder/inside.zip!source.txt")
        media = next(iterator)
        self.assertEqual(Path(media.local_path).read_bytes(), b"fake media bytes")
        self.assertEqual(media.name, "outer.tar!folder/inside.zip!photo.png")
        iterator.close()
        self.assertFalse(Path(media.local_path).exists())

    def test_pdf_dispatch_and_malicious_member_names_never_extract_paths(self):
        seen = []
        def pdf(path, coverage):
            seen.append(path)
            self.assertEqual(path.name, "document.pdf")
            self.assertEqual(path.read_bytes(), b"fake PDF dispatch")
            yield datasets._record("page content", path.name + "#page-1", 12, coverage)
        path = self.archive("pdf.zip", [("../../document.pdf", b"fake PDF dispatch")])
        with patch.object(datasets, "_iter_pdf", side_effect=pdf):
            rows, state = self.read(path)
        self.assertTrue(state.as_dict()["complete"])
        self.assertEqual(rows[0][0], "pdf.zip!../../document.pdf#page-1")
        self.assertTrue(all(not item.exists() for item in seen))
        self.assertFalse((self.root / "document.pdf").exists())

    def test_resource_pause_propagates_without_rejecting_or_skipping_member(self):
        path = self.archive("pause.zip", [("rows.parquet", b"deferred opaque bytes")])
        state = datasets.DatasetCoverage()
        seen = []
        def admission(stage, ram, disk):
            seen.append((stage, ram, disk))
            if disk:
                raise datasets.DatasetResourcePause("inert disk refusal")
        with self.assertRaises(datasets.DatasetResourcePause), patch.object(datasets, "_iter_columnar") as decoder:
            list(datasets.iter_dataset_records(path, coverage=state, _resource_admission=admission))
        decoder.assert_not_called()
        self.assertEqual(state.rejected_files, 0)
        self.assertTrue(state.traversal_incomplete)
        self.assertTrue(any(ram == 2 * 1024 * 1024 for _, ram, _ in seen))

    def test_corrupt_columnar_member_is_rejected_and_later_file_is_still_seen(self):
        path = self.archive("broken.zip", [("bad.parquet", b"broken"), ("tail.txt", b"tail observed")])
        rows, state = self.read(path)
        self.assertEqual([row[1] for row in rows], ["tail observed"])
        self.assertEqual(state.rejected_files, 1)
        self.assertEqual(state.errors[0]["source"], "broken.zip!bad.parquet")
        self.assertEqual(state.completed_files, 2)

    def test_member_failure_after_yielded_prefix_cannot_be_complete(self):
        def partial(path, _format, coverage):
            yield datasets._record("prefix", path.name + "#1", 6, coverage)
            raise ValueError("unread tail")
        path = self.archive("partial.tar", [("rows.parquet", b"inert reader")])
        with patch.object(datasets, "_iter_columnar", side_effect=partial):
            rows, state = self.read(path)
        self.assertEqual(rows[0][0], "partial.tar!rows.parquet#1")
        self.assertFalse(state.as_dict()["complete"])
        self.assertTrue(state.traversal_incomplete)

    def test_reader_is_closed_before_temporary_container_cleanup(self):
        events = []
        def leased(path, _format, coverage):
            try:
                yield datasets._record("one", path.name + "#1", 3, coverage)
            finally:
                events.append(("closed", path.exists()))
        path = self.archive("close.zip", [("one.arrow", b"inert reader")])
        with patch.object(datasets, "_iter_columnar", side_effect=leased):
            iterator = datasets.iter_dataset_records(path)
            next(iterator)
            iterator.close()
        self.assertEqual(events, [("closed", True)])


if __name__ == "__main__":
    unittest.main()
