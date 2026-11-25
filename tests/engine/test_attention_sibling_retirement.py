"""Extract the actual complete-input owner path; no decoder/brain construction."""
import ast
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, List, Optional, Tuple
import unittest
from unittest.mock import patch

import torch

from . import test_attention_page_read_session as pages


retirement = importlib.import_module(pages.PACKAGE + ".cached_activity_snapshot")


class AttentionSiblingRetirementTests(unittest.TestCase):
    setUp = pages.AttentionPageIOCases.setUp
    _ledger_pager = pages.AttentionPageIOCases._ledger_pager

    def _forward_workers(self):
        source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        tree = ast.parse(source.read_text())
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        attention = classes["CausalSelfAttention"]
        block = classes["DecoderBlock"]
        forward_attention, attend = (next(node for node in attention.body
            if isinstance(node, ast.FunctionDef) and node.name == name) for name in ("forward_cached", "_attend"))
        forward_block = next(node for node in block.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward_cached")
        forward_attention.name, forward_block.name = "attention_cached", "block_cached"
        forward_block.decorator_list = []  # Local method, prior to any regional transfer.
        scope = dict(__name__=__name__, torch=torch, dataclass=dataclass, Any=Any, Tuple=Tuple, Optional=Optional,
            PagedTensorSequence=pages.A.PagedTensorSequence, exact_causal_attention=pages.A.exact_causal_attention,
            current_working_attention_pager=pages.A.current_working_attention_pager,
            retire_activity_siblings=retirement.retire_activity_siblings)
        exec(compile(ast.Module(body=[classes["_AttentionInferenceCache"], attend, forward_attention, forward_block],
            type_ignores=[]), str(source), "exec"), scope)
        attention = SimpleNamespace(training=False, n_heads=1, head_dim=2, query_chunk_tokens=2, key_chunk_tokens=3,
            dropout=0.0, output=lambda tensor: tensor)
        attention._project = lambda hidden, position: (hidden.unsqueeze(1), (hidden + position).unsqueeze(1),
            hidden.flip(-1).unsqueeze(1))
        attention.forward_cached = lambda hidden, cache=None: scope["attention_cached"](attention, hidden, cache)
        attention._attend = lambda *args: scope["_attend"](attention, *args)
        block = SimpleNamespace(attention=attention, attention_norm=lambda value: value,
            feed_forward_norm=lambda value: value, feed_forward=lambda value: value * 0.25)
        return attention, block, scope["block_cached"]

    @staticmethod
    def _small_tokens(count):
        return torch.arange(count * 2, dtype=torch.float32).reshape(1, count, 2) / 8

    def test_fresh_attention_stop_preserves_refused_key_and_retires_value(self):
        pager, ledger = self._ledger_pager("cached-attention-stop")
        attention, _, _ = self._forward_workers()
        stop, refusal = InterruptedError("stop in attention"), OSError("fresh key retirement refused")
        captured = []

        def attend(_query, keys, values, _offset):
            captured.extend((keys, values))
            raise stop

        retire = pager._retire_page_backing

        def refuse_key(page):
            if page.identifier in captured[0].pages:
                raise refusal
            return retire(page)

        attention._attend = attend
        try:
            with pager.activate(), torch.no_grad(), patch.object(pager, "_retire_page_backing", refuse_key):
                with self.assertRaises(InterruptedError) as caught:
                    attention.forward_cached(self._small_tokens(2))
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error, refusal)
            key, value = captured
            self.assertFalse(key._closed)
            self.assertTrue(value._closed)
            self.assertEqual(pager.status()["livePages"], 1)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            stop.retirement_owner.close()
            self.assertEqual(pager.status()["livePages"], 0)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            for sequence in captured:
                sequence.close()

    def test_value_build_stop_keeps_both_exact_pending_sequences(self):
        pager, ledger = self._ledger_pager("cached-value-build-stop")
        attention, _, _ = self._forward_workers()
        stop = InterruptedError("stop before the second value page")
        key_refused, value_refused = OSError("key pending"), OSError("value pending")
        stage, key_ids, value_ids, attempts = [], [], [], []
        sequences = []
        sequence, save, retire = pager.sequence, pager.save_page, pager._retire_page_backing

        def create(tensor):
            stage.append("key" if not stage else "value")
            try:
                result = sequence(tensor)
            except BaseException as error:
                nested = getattr(error, "retirement_owner", None)
                if isinstance(nested, pages.A.PagedTensorSequence):
                    sequences.append(nested)
                raise
            sequences.append(result)
            return result

        def save_with_stop(*args, **kwargs):
            own = value_ids if stage[-1] == "value" else key_ids
            if own is value_ids and own:
                raise stop
            identifier = save(*args, **kwargs)
            own.append(identifier)
            return identifier

        def refuse_both(page):
            if value_ids and page.identifier == value_ids[0]:
                attempts.append("value")
                raise value_refused
            if key_ids and page.identifier == key_ids[0]:
                attempts.append("key")
                raise key_refused
            return retire(page)

        try:
            with pager.activate(), torch.no_grad(), patch.object(pager, "sequence", create), \
                    patch.object(pager, "save_page", save_with_stop), patch.object(pager, "_retire_page_backing", refuse_both):
                with self.assertRaises(InterruptedError) as caught:
                    attention.forward_cached(self._small_tokens(5))
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error, value_refused)
            self.assertEqual(attempts, ["value", "value", "key"])
            self.assertEqual(pager.status()["livePages"], 3)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            self.assertIsNot(stop.retirement_owner, pager)
            stop.retirement_owner.close()
            self.assertTrue(all(owner._closed for owner in sequences))
            self.assertEqual(pager.status()["livePages"], 0)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            for owner in sequences:
                owner.close()

    def test_block_stop_retires_fresh_attention_but_does_not_own_borrowed_cache(self):
        pager, ledger = self._ledger_pager("cached-block-stop")
        attention, block, run = self._forward_workers()
        hidden = self._small_tokens(2)
        originals = []
        attend = attention._attend

        def capture(query, keys, values, offset):
            originals.append((keys, values))
            return attend(query, keys, values, offset)

        attention._attend = capture
        stop = InterruptedError("stop in block feed-forward")

        def fail(_):
            raise stop

        try:
            with torch.no_grad():
                reference, dense = run(block, hidden)
                next_reference, _ = run(block, hidden[:, :1], dense)
                originals.clear()
                with pager.activate():
                    success, cache = run(block, hidden)
                    self.assertTrue(pages.raw_equal(success, reference))
                    coalesced, returned = run(block, hidden[:, :1], cache)
                    self.assertIs(returned, cache)
                    self.assertTrue(pages.raw_equal(coalesced, next_reference))
                    kept = ledger.status()["physicalSpillUsageBytes"]
                    self.assertGreater(kept, 0)
                    self.assertEqual(pager.status()["livePages"], 2)
                    block.feed_forward = fail
                    with self.assertRaises(InterruptedError) as caught:
                        run(block, hidden)
                    self.assertIs(caught.exception, stop)
                    self.assertTrue(all(value._closed for value in originals[-1]))
                    self.assertEqual(ledger.status()["physicalSpillUsageBytes"], kept)
                    with self.assertRaises(InterruptedError) as caught:
                        run(block, hidden[:, :1], cache)
                    self.assertIs(caught.exception, stop)
                    self.assertIs(originals[-1][0], cache.key)
                    self.assertIs(originals[-1][1], cache.value)
                    self.assertFalse(cache.key._closed)
                    self.assertFalse(cache.value._closed)
                    self.assertEqual(cache.key.length, 4)
                    self.assertEqual(cache.value.length, 4)
                    cache.close()
                    self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            for pair in originals:
                for owner in pair:
                    if isinstance(owner, pages.A.PagedTensorSequence):
                        owner.close()

    def _generation_worker(self, *, restore=None, features=None):
        source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        tree = ast.parse(source.read_text())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        method = next(node for node in decoder.body if isinstance(node, ast.FunctionDef)
            and node.name == "_generation_step_bounded")
        cache = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_DecoderInferenceCache")
        scope = dict(__name__=__name__, __package__=pages.PACKAGE, torch=torch, dataclass=dataclass,
            Any=Any, List=List, Tuple=Tuple, Optional=Optional, _WorkspaceInferenceChunk=Any,
            _AttentionInferenceCache=Any, begin_feature_prefill=lambda *_: features,
            current_layer_loop_policy=lambda: None, decoder_layer_loop_policy=lambda *_: None,
            restore_exact_prefill=lambda *_: restore, remember_exact_prefill=lambda *_: None,
            retire_activity_siblings=retirement.retire_activity_siblings)
        exec(compile(ast.Module(body=[cache, method], type_ignores=[]), str(source), "exec"), scope)
        return scope[method.name]

    def test_streamed_prefill_stop_retires_other_layer_when_first_layer_refuses(self):
        pager, ledger = self._ledger_pager("streamed-prefill-stop")
        worker = self._generation_worker()
        issued = []
        stop = InterruptedError("stop in the next original layer")
        refusal = OSError("first layer did not retire")

        def layer(hidden, _):
            page = pager.sequence(hidden.unsqueeze(1))
            issued.append(page)
            return hidden, page

        def stop_layer(*_):
            raise stop

        workspace = SimpleNamespace(training=False, causal_summaries=lambda hidden, **_: hidden)
        standin = SimpleNamespace(_modules={}, training=False, _generation_signature=lambda _: ("fixed",),
            config=SimpleNamespace(max_seq_len=8), global_workspace=workspace,
            blocks=[SimpleNamespace(attention=SimpleNamespace(training=False), forward_cached=forward)
                for forward in (layer, layer, stop_layer)], _working_pager=lambda: pager,
            _prefill_block_tokens=lambda _: 4, _prefill_block_bytes=lambda *_: 32768,
            embedding=lambda ids: ids.float().unsqueeze(-1).repeat(1, 1, 2), workspace_strength=lambda: 1)
        retire = pager._retire_page_backing

        def refuse_first(page):
            if page.identifier == issued[0].pages[0]:
                raise refusal
            return retire(page)

        try:
            with torch.no_grad(), patch.object(pager, "_retire_page_backing", refuse_first):
                with self.assertRaises(InterruptedError) as caught:
                    worker(standin, torch.tensor([[1, 2, 3, 4]]), None, None)
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error, refusal)
            self.assertFalse(issued[0]._closed)
            self.assertTrue(issued[1]._closed)
            self.assertEqual(pager.status()["livePages"], 1)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            stop.activity_retirement_owner.close()
            self.assertEqual(pager.status()["livePages"], 0)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            for page in issued:
                page.close()

    def test_stop_in_final_pooled_state_retires_restored_prefix_pages(self):
        pager, ledger = self._ledger_pager("pooled-prefix-stop")
        stop = InterruptedError("stop in the original pooled-state divide")

        class HiddenSum:
            def __truediv__(self, divisor):
                if divisor != 2.0:
                    raise AssertionError("incorrect sequence divisor")
                raise stop

        inputs = torch.tensor([[1, 2]])
        source = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
        keys, values = pager.sequence(source), pager.sequence(source.flip(-1))
        self.addCleanup(keys.close); self.addCleanup(values.close)
        restored = SimpleNamespace(length=2, workspace=[keys], attention=[values], memory_hidden=None,
            hidden_sum=HiddenSum(), neural_state=source.squeeze(1))
        worker = self._generation_worker(restore=restored)
        standin = SimpleNamespace(_modules={}, training=False, _generation_signature=lambda _: ("fixed",),
            config=SimpleNamespace(max_seq_len=8), global_workspace=SimpleNamespace(training=False),
            blocks=(), _working_pager=lambda: pager, _prefill_block_tokens=lambda _: 4)
        with torch.no_grad(), self.assertRaises(InterruptedError) as caught:
            worker(standin, inputs, None, None)
        self.assertIs(caught.exception, stop)
        self.assertTrue(keys._closed)
        self.assertTrue(values._closed)
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_reused_feature_pages_have_one_owner_across_result_delivery(self):
        for boundary in ("before-delivery", "feature-close", "success"):
            with self.subTest(boundary=boundary):
                pager, ledger = self._ledger_pager(boundary)
                stop = InterruptedError("original stop at " + boundary)
                source = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
                page = pager.sequence(source.unsqueeze(1))
                self.addCleanup(page.close)
                events = []

                def close_cache():
                    events.append("retire")
                    page.close()

                def finish(*_):
                    if boundary == "before-delivery":
                        raise stop

                def deliver():
                    events.append("deliver")
                    features._cache_delivered, features.cache = True, None

                def close_features():
                    events.append("feature-close")
                    if features.cache is not None:
                        cache, features.cache = features.cache, None
                        cache.close()
                    if boundary == "feature-close":
                        raise stop

                ops = ModuleType(pages.PACKAGE + ".ultra_native_cortical_runtime")
                ops.causal_experts = lambda _, hidden, **__: (hidden, None)
                ops.cortical_hidden = lambda _, hidden, **__: hidden
                restored = SimpleNamespace(length=2, workspace=[], attention=[page], memory_hidden=None, close=close_cache)
                features = SimpleNamespace(cache=restored, reused=True, prefix_length=2, _cache_delivered=False,
                    materialized=SimpleNamespace(rows=((0, 2, (source, None, None)),)), pure_begin=lambda: None,
                    pure_end=lambda: None, replay=lambda: features.materialized.rows, finish=finish,
                    deliver_cache=deliver, close=close_features)
                standin = SimpleNamespace(_modules={}, training=False, _generation_signature=lambda _: ("fixed",),
                    config=SimpleNamespace(max_seq_len=8), global_workspace=SimpleNamespace(training=False),
                    blocks=(), _working_pager=lambda: pager, _prefill_block_tokens=lambda _: 4,
                    _ultra_cortical_region=True, final_norm=lambda x: x, language_head=lambda x: x)
                worker = self._generation_worker(features=features)
                input_ids = torch.tensor([[1, 2]])
                with patch.dict(sys.modules, {ops.__name__: ops}), torch.no_grad():
                    if boundary == "success":
                        logits, result = worker(standin, input_ids, None, None)
                        self.assertTrue(torch.equal(logits, source[:, -1]))
                        self.assertEqual(events, ["deliver", "feature-close"])
                        self.assertIs(result.attention[0], page)
                        self.assertFalse(page._closed)
                        result.close()
                    else:
                        with self.assertRaises(InterruptedError) as caught:
                            worker(standin, input_ids, None, None)
                        self.assertIs(caught.exception, stop)
                        expected = (["feature-close", "retire"] if boundary == "before-delivery"
                            else ["deliver", "feature-close"])
                        self.assertEqual(events, expected)
                self.assertTrue(page._closed)
                self.assertEqual(pager.status()["livePages"], 0)
                self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_whole_input_stop_retains_only_refused_key_sequence_and_retires_value(self):
        pager, ledger = self._ledger_pager("whole-input-stop")
        source = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"
        tree = ast.parse(source.read_text())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        method = next(node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == "encode_whole")
        method.decorator_list = []
        captured = []
        stop = InterruptedError("Stop in the original whole-input attention call")
        refusal = OSError("cold first sequence retirement refused")

        def stop_in_attention(_query, keys, values, **_options):
            captured.extend((keys, values))
            raise stop
        scope = dict(torch=torch, Optional=__import__("typing").Optional, PagedTensorSequence=pages.A.PagedTensorSequence,
            exact_causal_attention=stop_in_attention, retire_activity_siblings=getattr(retirement, "retire_activity_siblings", None))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), "exec"), scope)
        workspace = SimpleNamespace(key=lambda x: x, value=lambda x: x, query=lambda x: x, norm=lambda x: x,
            slots=1, query_chunk_slots=1, iterations=1, _latent_rows=lambda *_: torch.zeros((1, 2)))
        standin = SimpleNamespace(_working_pager=lambda: pager, config=SimpleNamespace(max_seq_len=8),
            global_workspace=workspace, _prefill_block_tokens=lambda _batch: 4,
            _prefill_block_bytes=lambda *_: 32768, embedding=lambda ids: ids.float().unsqueeze(-1).repeat(1, 1, 2))
        retire = pager._retire_page_backing
        def refuse_key(page):
            if captured and page.identifier == captured[0].pages[0]:
                raise refusal
            return retire(page)
        try:
            with torch.no_grad(), patch.object(pager, "_retire_page_backing", refuse_key):
                with self.assertRaises(InterruptedError) as caught:
                    scope["encode_whole"](standin, torch.tensor([[1, 2, 3, 4]]))
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error, refusal)
            keys, values = captured
            self.assertFalse(keys._closed)
            self.assertTrue(values._closed)
            self.assertEqual(pager.status()["livePages"], 1)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            stop.activity_retirement_owner.close()
            self.assertTrue(keys._closed)
            self.assertEqual(pager.status()["livePages"], 0)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
        finally:
            for sequence in captured:
                sequence.close()

    def test_retry_never_repeats_an_acknowledged_sibling(self):
        events = []
        refusal = OSError("first sibling must be retried")
        class Piece:
            def __init__(self, key): self.key, self.fail = key, key == "first"
            def close(self):
                events.append(self.key)
                if self.fail:
                    self.fail = False
                    raise refusal
        first, second = Piece("first"), Piece("second")
        with self.assertRaises(OSError) as caught:
            retirement.retire_activity_siblings((first, second))
        self.assertIs(caught.exception, refusal)
        self.assertEqual(events, ["first", "second"])
        refusal.activity_retirement_owner.close()
        refusal.activity_retirement_owner.close()
        self.assertEqual(events, ["first", "second", "first"])

    def test_outer_retirement_keeps_pending_inner_and_excludes_borrowed_pages(self):
        pager, ledger = self._ledger_pager("nested-cached-forward-stop")
        source = self._small_tokens(2).unsqueeze(1)
        keys, values, sibling, borrowed = (pager.sequence(source + offset) for offset in range(4))
        self.addCleanup(keys.close); self.addCleanup(values.close)
        self.addCleanup(sibling.close); self.addCleanup(borrowed.close)
        stop = InterruptedError("original operation stopped")
        inner, outer = OSError("inner key cleanup refused"), OSError("outer sibling cleanup refused")
        key_id, value_id, sibling_id, borrowed_id = (sequence.pages[0]
            for sequence in (keys, values, sibling, borrowed))
        attempts = []
        retire = pager._retire_page_backing
        refusing = True

        def refuse(page):
            attempts.append(page.identifier)
            if refusing and page.identifier == key_id:
                raise inner
            if refusing and page.identifier == sibling_id:
                raise outer
            return retire(page)

        with patch.object(pager, "_retire_page_backing", refuse):
            retirement.retire_activity_siblings((keys, values), operation_error=stop)
            original_pending = stop.retirement_owner
            retirement.retire_activity_siblings((sibling,), operation_error=stop)
            self.assertIsNot(stop.retirement_owner, original_pending)
            self.assertIs(stop.retirement_owner, stop.activity_retirement_owner)
            self.assertIs(stop.cleanup_error, inner)
            self.assertEqual(attempts, [key_id, value_id, sibling_id])
            self.assertTrue(values._closed)
            self.assertEqual(pager.status()["livePages"], 3)
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            refusing = False
            stop.retirement_owner.close()
            stop.retirement_owner.close()
            self.assertEqual(attempts, [key_id, value_id, sibling_id, key_id, sibling_id])
        self.assertTrue(keys._closed)
        self.assertTrue(sibling._closed)
        self.assertFalse(borrowed._closed)
        self.assertEqual(borrowed.pages, [borrowed_id])
        self.assertTrue(pages.raw_equal(borrowed.read(0, 2, torch.device("cpu")), source + 3))
        self.assertEqual(pager.status()["livePages"], 1)
        borrowed.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
