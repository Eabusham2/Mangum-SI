"""Optional plain spans through the ordinary JSONL consumer, no engine run."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import test_giant_record_spools as fixtures


spools, datasets = fixtures.spools, fixtures.datasets
prep = importlib.import_module(fixtures.PACKAGE + ".dataset_preparation")
spans = importlib.import_module(fixtures.PACKAGE + ".jsonl_plain_spans")
runtime = importlib.import_module(fixtures.PACKAGE + ".jsonl_span_runtime")


class JsonlPlainSpanTests(unittest.TestCase):
    def setUp(self):
        restore = patch.object(runtime, "_witness", None)
        restore.start(); self.addCleanup(restore.stop)
        if not runtime.initialize_at_worker_startup():
            self.skipTest("this runtime uses literal JSONL")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def collect(self, path, *, prepared, offer):
        coverage = datasets.DatasetCoverage()
        delivered = []
        witness = runtime._witness if offer else None
        with patch.object(runtime, "_witness", witness), prep.preparation_scope():
            stream = (prep.prepared_dataset_records if prepared else datasets.iter_dataset_records)(
                path, coverage=coverage, _resource_admission=lambda *_: None)
            if prepared:
                self.assertTrue(hasattr(stream, "worker"))
            for record in stream:
                payload = record.text_payload
                digest = hashlib.sha256()
                ends = []
                if payload:
                    for text, end in payload.windows():
                        digest.update(text.encode("utf-8"))
                        ends.append(end)
                    if payload.dialogue:
                        digest.update(payload.dialogue.sha256.encode())
                        for index in range(payload.dialogue.pair_count):
                            human, brain = payload.dialogue.pair(index)
                            digest.update(human.sha256.encode()); digest.update(brain.sha256.encode())
                else:
                    digest.update(record.text.encode())
                delivered.append((record.bytes_read, record.provenance, digest.hexdigest(), ends))
        return coverage.as_dict(), delivered

    def test_real_serial_and_borrowed_prepared_frames_preserve_rows_and_offer_only_plain(self):
        records = [
            {"text": "αé🦊 test " * 9500},
            {"text": "x" * 20000 + 'é\\\n"' * 20000},
            {"messages": [{"role": "user", "content": "a useful question " * 6200},
                          {"role": "assistant", "content": "a useful answer Ω " * 6200}]},
        ]
        file = self.root / "input.jsonl"
        file.write_bytes(b"\xef\xbb\xbf" + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8") +
            b'{"text":"' + b"z" * 66000 + b'\xff end"}\n')
        original, offers = spans.use_plain_row, []
        def offered(*args):
            result = original(*args)
            if result:
                offers.append(args[:2])
            return result
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                reference = self.collect(file, prepared=prepared, offer=False)
                offers.clear()
                with patch.object(spans, "use_plain_row", offered):
                    self.assertEqual(self.collect(file, prepared=prepared, offer=True), reference)
                # Each eligible row admits the recognizer and the decoder;
                # the dense suffix row must never enter either optional lane.
                self.assertEqual(len(offers), 6)

    def test_used_span_then_stop_before_the_original_next_refill(self):
        for mode in ("frame", "parse"):
            with self.subTest(mode=mode):
                consumed = []
                original, pairs, _address = spans.resident_span
                def append(*parts):
                    used = original(*parts)
                    if used:
                        consumed.append(used)
                    return used
                anchor = append.__code__
                span = (append, pairs + runtime.observer_pairs(append), id(anchor))
                stop = InterruptedError("Stop before refill after confirmed span")
                def boundary():
                    if consumed:
                        raise stop
                with io.StringIO('{"text":"' + "ordinary text " * 5500 + '"}') as source, \
                        spools.parser_admission(lambda *_: None), spools.parser_cancellation(boundary), \
                        self.assertRaises(InterruptedError) as caught:
                    if mode == "frame":
                        cursor = spools.BoundedCharacters(source)
                        spools.capture_json_value(cursor, cursor.nonspace(), _span=span)
                    else:
                        spools.parse_spooled_json(source, ("text",), set(), _span=span)
                self.assertIs(caught.exception, stop)
                self.assertGreater(sum(consumed), 14000)

    def test_late_code_replacement_cannot_delegate_away_a_stop_after_a_span(self):
        getter = spools.BoundedCharacters.get
        old_code = getter.__code__
        import types
        clone = types.FunctionType(old_code, getter.__globals__, getter.__name__, getter.__defaults__, getter.__closure__)
        stop = InterruptedError("in-place delegated reader must see its Stop")
        def replacement(self):
            if self.offset == 1000:
                raise _span_stop_fixture
            return _span_clone_fixture(self)
        class OnSecondRead(io.StringIO):
            count = 0
            def read(self, size):
                self.count += 1
                value = super().read(size)
                if self.count == 2:
                    getter.__code__ = replacement.__code__
                return value
        for mode in ("frame", "parse"):
            with self.subTest(mode=mode), patch.dict(spools.__dict__, _span_stop_fixture=stop, _span_clone_fixture=clone):
                try:
                    with OnSecondRead('{"text":"' + "a" * 45000 + '"}') as source, \
                            spools.parser_admission(lambda *_: None), self.assertRaises(InterruptedError) as caught:
                        if mode == "frame":
                            cursor = spools.BoundedCharacters(source)
                            spools.capture_json_value(cursor, cursor.nonspace(), _span=spans.resident_span)
                        else:
                            spools.parse_spooled_json(source, ("text",), set(), _span=spans.resident_span)
                finally:
                    getter.__code__ = old_code
                self.assertIs(caught.exception, stop)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires local Python monitoring")
    def test_late_local_getter_observer_keeps_stop_inside_the_active_span_route(self):
        monitor = sys.monitoring
        code = spools.BoundedCharacters.get.__code__
        slot = next((slot for slot in range(6) if monitor.get_tool(slot) is None
            and not monitor.get_events(slot) and not monitor.get_local_events(slot, code)), None)
        if slot is None:
            self.skipTest("no free monitoring slot")
        seen = []
        stop = InterruptedError("observed getter after an earlier accepted span")
        def observe(*_args):
            seen.append(True)
            if len(seen) == 1000:
                raise stop
        class ArmOnRefill(io.StringIO):
            count = 0
            def read(self, size):
                self.count += 1
                value = super().read(size)
                if self.count == 2:
                    monitor.set_local_events(slot, code, monitor.events.PY_START)
                return value
        monitor.use_tool_id(slot, "JSONL active-span regression")
        monitor.register_callback(slot, monitor.events.PY_START, observe)
        try:
            with ArmOnRefill('{"text":"' + "a" * 49000 + '"}') as source, \
                    spools.parser_admission(lambda *_: None), self.assertRaises(InterruptedError) as caught:
                spools.parse_spooled_json(source, ("text",), set(), _span=spans.resident_span)
            self.assertIs(caught.exception, stop)
            self.assertEqual((len(seen), source.count), (1000, 2))
        finally:
            monitor.set_local_events(slot, code, 0)
            monitor.register_callback(slot, monitor.events.PY_START, None)
            monitor.free_tool_id(slot)
