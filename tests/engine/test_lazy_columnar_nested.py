"""Parser-only native views; no brain, model, training or huge corpus."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as arrow
import pyarrow.parquet as parquet
from omni_core import datasets


class LazyNestedColumnarTests(unittest.TestCase):
    def row(self, value):
        return next(datasets._bounded_columnar_rows(arrow.RecordBatch.from_pylist([value]), arrow))

    def test_nested_children_preserve_exact_json_without_whole_struct_or_list_conversion(self):
        value = {"details": {"items": [1, None, 3], "more": {"unicode": "中文🙂"}}}
        row = self.row(value)
        self.assertIsInstance(row["details"], datasets.ColumnarMapping)
        self.assertIsInstance(row["details"]["items"], datasets.ColumnarSequence)
        self.assertEqual(json.loads("".join(datasets._bounded_json_encoding(row))), value)

    def test_nested_large_string_uses_native_view_and_complete_leased_learning_text(self):
        text = "中文🙂\n" * 12_000
        row = self.row({"details": {"items": [text, "tail"]}})
        self.assertIsInstance(row["details"]["items"][0], datasets.ColumnarTextValue)
        payload, _, rejection = datasets._training_value(row)
        try:
            self.assertIsNone(rejection)
            complete = "".join(piece for piece, _ in payload.windows())
            self.assertEqual(json.loads(complete), {"details": {"items": [text, "tail"]}})
        finally: payload.close()

    def test_typed_dialogue_keeps_all_nested_targets_in_a_lease(self):
        row = self.row({"messages": [{"role": "user", "content": "a human question"},
                                     {"role": "assistant", "content": "the observed answer"}]})
        payload, provenance, rejection = datasets._training_value(row)
        try:
            self.assertIsNone(rejection)
            complete = "".join(piece for piece, _ in payload.windows())
            self.assertIn("a human question", complete)
            self.assertIn("the observed answer", complete)
            self.assertEqual(provenance["format"], "typed-dialogue")
        finally: payload.close()

    def test_binary_literal_matches_previous_semantics_in_bounded_pieces(self):
        for value in (b"plain", b"a'b", b'a"b', b'a\'"\\\n\x00\xff'):
            row = self.row({"blob": value})
            encoded = json.loads("".join(datasets._bounded_json_encoding(row)))
            self.assertEqual(encoded["blob"], str(value))

    def test_parquet_binary_keeps_exact_contents_and_late_literal_stop(self):
        runtime = datasets._jsonl_runtime
        if arrow.__version__ != "22.0.0" or not runtime.legacy or not runtime.initialize_at_worker_startup():
            self.skipTest("requires the qualified CPython and PyArrow parser runtime")
        block = datasets.TEXT_BLOCK_CHARS
        values = (b"'" + b"x" * (block - 1) + b'"\\\x00\xff',
                  bytes(range(256)) * (block * 3 // 256), b"tail")

        class Stop(BaseException):
            pass

        def capture(path, restore_profile=False):
            stop = Stop("late literal escape")
            admissions, rows, original_ord_calls = [], [], []
            coverage = datasets.DatasetCoverage()
            code = datasets.ColumnarBinaryValue.literal_chunks.__code__
            before = sys.getprofile()

            def observer(frame, event, arg):
                if frame.f_code is code and event == "c_call" and arg is ord:
                    original_ord_calls.append(True)
                    raise stop

            def admit(stage, ram, disk):
                admissions.append((stage, ram, disk))
                if restore_profile and stage == "text record spool" and sys.getprofile() is None:
                    sys.setprofile(observer)

            stopped = False
            try:
                for row in datasets.iter_dataset_records(path, coverage=coverage, _resource_admission=admit):
                    text = (row.text if row.text_payload is None else
                            "".join(piece for piece, _offset in row.text_payload.windows()))
                    rows.append((row.name, row.bytes_read, row.provenance, json.loads(text)["blob"]))
            except Stop as error:
                self.assertIs(error, stop)
                stopped = True
            finally:
                sys.setprofile(before)
            return rows, admissions, coverage.__dict__, stopped, original_ord_calls

        with tempfile.TemporaryDirectory(prefix="columnar-literal-contract-") as directory:
            path = Path(directory) / "entries.parquet"
            parquet.write_table(arrow.table({"blob": list(values)}), path, compression="NONE")
            for late in (False, True):
                with self.subTest(late=late):
                    with patch.object(runtime, "_witness", None):
                        expected = capture(path, late)
                    qualify = datasets._qualified_parquet_binary
                    successes = []

                    def observed(value, source):
                        yes = qualify(value, source)
                        if yes:
                            successes.append(True)
                        return yes

                    with patch.object(datasets, "_qualified_parquet_binary", side_effect=observed):
                        actual = capture(path, late)
                    self.assertEqual(actual, expected)
                    self.assertTrue(successes)
                    self.assertEqual(actual[3:], (late, [True] if late else []))
                    if not late:
                        self.assertEqual([row[-1] for row in actual[0]], [repr(item) for item in values])

    def test_map_dictionary_and_null_views_visit_every_value(self):
        mapping = arrow.scalar([("one", 1), ("two", None)], type=arrow.map_(arrow.string(), arrow.int64()))
        view = datasets._columnar_value(mapping, arrow)
        self.assertEqual(json.loads("".join(datasets._bounded_json_encoding(view))), [["one", 1], ["two", None]])
        dictionary = arrow.DictionaryArray.from_arrays([0], ["value"])[0]
        self.assertEqual(datasets._columnar_value(dictionary, arrow), "value")
        self.assertIsNone(datasets._columnar_value(arrow.scalar(None), arrow))


if __name__ == "__main__": unittest.main()
