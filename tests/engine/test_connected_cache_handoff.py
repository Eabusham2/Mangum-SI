"""Actual connected stage and block over private paged KV; no model construction."""
from contextlib import contextmanager
import gc
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_attention_page_read_session as pages


class ConnectedCacheHandoffCases(unittest.TestCase):
    setUp = pages.AttentionPageIOCases.setUp
    _ledger_pager = pages.AttentionPageIOCases._ledger_pager

    def _stage(self, name):
        pager, ledger = self._ledger_pager(name)
        model = importlib.import_module(pages.PACKAGE + ".model")
        bank = importlib.import_module(pages.PACKAGE + ".connected_prefix_bank")
        history = importlib.import_module(pages.PACKAGE + ".generation_history")

        def finish_history():
            gc.collect()
            history.retry_generation_history_cleanup()

        self.addCleanup(finish_history)
        activity = torch.tensor([[[0.125, 0.375]]], dtype=torch.float32)
        attention = SimpleNamespace(training=False, n_heads=1, head_dim=2,
            query_chunk_tokens=2, key_chunk_tokens=3, dropout=0.0, output=lambda value: value)
        attention._project = lambda hidden, position: (hidden.unsqueeze(1),
            (hidden + position).unsqueeze(1), hidden.flip(-1).unsqueeze(1))
        attention._attend = lambda *args: model.CausalSelfAttention._attend(attention, *args)
        attention.forward_cached = lambda hidden, state: model.CausalSelfAttention.forward_cached(attention, hidden, state)
        block = SimpleNamespace(attention=attention, attention_norm=lambda value: value,
            feed_forward_norm=lambda value: value, feed_forward=lambda value: value * 0.25)
        local = model.DecoderBlock.forward_cached.__wrapped__

        brain = SimpleNamespace(decoder=object(), resource_policy=pager.resource_policy)
        # No graph or model constructor. Route/source eligibility is controlled
        # here; forward, prefix stage, COW reservation and SQLite paging are real.
        with patch.object(bank, "_routes", return_value={}):
            wave = bank.ConnectedStageWave(brain, (object(), object()), None)
        self.addCleanup(wave.close)
        ops = object.__new__(bank.StageOps)
        ops.kind, ops.brain, ops.pager, ops.policy = "block", brain, pager, pager.resource_policy
        ops.stage_source = (None, None, None, (0,))
        ops.unchanged = lambda: True
        wave.context = lambda *_: ops

        @contextmanager
        def activate():
            token = bank._CONNECTED.set(wave)
            try:
                with pager.activate(), torch.no_grad():
                    yield
            finally:
                bank._CONNECTED.reset(token)

        issued = []

        def run(state=None):
            def body():
                output, returned = local(block, activity, state)
                issued.append(returned)
                self.addCleanup(returned.close)
                return (output,), returned
            return bank.connected_stage(None, 0, block, None, 0, "block", 0, activity, state, body)

        def reference():
            with torch.no_grad():
                output, _ = local(block, activity)
            return output

        return SimpleNamespace(pager=pager, ledger=ledger, policy=pager.resource_policy,
            model=model, activity=activity, wave=wave, activate=activate, issued=issued,
            run=run, reference=reference)

    def test_stop_in_post_forward_cow_admission_retires_only_unreturned_pages(self):
        fixture = self._stage("connected-fresh-caller-handoff")
        other = fixture.pager.sequence(fixture.activity.unsqueeze(1))
        self.addCleanup(other.close)
        stop, refusal = InterruptedError("post-forward COW admission stopped"), OSError("unreturned key did not retire")
        reserve, retire = fixture.policy.reserve_ram, fixture.pager._retire_page_backing
        attempts = []

        def interrupted(size, purpose=""):
            if purpose == "exact prefix COW cache containers":
                self.assertEqual(len(fixture.issued), 1)
                self.assertEqual(fixture.pager.status()["livePages"], 3)
                raise stop
            return reserve(size, purpose)

        def refuse_key(page):
            attempts.append(page.identifier)
            if page.identifier in fixture.issued[0].key.pages:
                raise refusal
            return retire(page)

        with fixture.activate(), patch.object(fixture.policy, "reserve_ram", interrupted), \
                patch.object(fixture.pager, "_retire_page_backing", refuse_key), \
                self.assertRaises(InterruptedError) as caught:
            fixture.run()
        self.assertIs(caught.exception, stop)
        self.assertIs(getattr(stop, "cleanup_error", None), refusal)
        (fresh,) = fixture.issued
        self.assertFalse(fresh.key._closed)
        self.assertTrue(fresh.value._closed)
        self.assertFalse(other._closed)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(fixture.pager.status()["livePages"], 2)
        self.assertGreater(fixture.ledger.status()["physicalSpillUsageBytes"], 0)
        stop.retirement_owner.close()
        self.assertEqual(fixture.pager.status()["livePages"], 1)
        other.close()
        self.assertEqual(fixture.ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertFalse(fixture.wave.busy)

    def test_stop_in_post_forward_cow_admission_does_not_adopt_caller_cache(self):
        fixture = self._stage("connected-borrowed-caller-handoff")
        sample = fixture.activity.unsqueeze(1)
        borrowed = fixture.model._AttentionInferenceCache(fixture.pager.sequence(sample), fixture.pager.sequence(sample))
        self.addCleanup(borrowed.close)
        stop = InterruptedError("post-forward COW admission stopped")
        reserve = fixture.policy.reserve_ram

        def interrupted(size, purpose=""):
            if purpose == "exact prefix COW cache containers":
                self.assertEqual(len(fixture.issued), 1)
                self.assertIs(fixture.issued[0], borrowed)
                raise stop
            return reserve(size, purpose)

        with fixture.activate(), patch.object(fixture.policy, "reserve_ram", interrupted), \
                self.assertRaises(InterruptedError) as caught:
            fixture.run(borrowed)
        self.assertIs(caught.exception, stop)
        self.assertFalse(borrowed.key._closed)
        self.assertFalse(borrowed.value._closed)
        self.assertEqual(fixture.pager.status()["livePages"], 2)
        self.assertGreater(fixture.ledger.status()["physicalSpillUsageBytes"], 0)
        borrowed.close()
        self.assertEqual(fixture.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_stop_in_post_fork_byte_proof_retires_both_new_references(self):
        fixture = self._stage("connected-post-fork-caller-handoff")
        stop = InterruptedError("post-forward cache proof stopped")
        reserve = fixture.policy.reserve_ram

        def interrupted(size, purpose=""):
            if purpose == "connected pure stage cache proof" and fixture.issued:
                (fresh,) = fixture.issued
                self.assertEqual(fixture.pager.status()["livePages"], 2)
                self.assertEqual([fixture.pager._pages[sequence.pages[0]].references
                                  for sequence in (fresh.key, fresh.value)], [2, 2])
                raise stop
            return reserve(size, purpose)

        with fixture.activate(), patch.object(fixture.policy, "reserve_ram", interrupted), \
                self.assertRaises(InterruptedError) as caught:
            fixture.run()
        self.assertIs(caught.exception, stop)
        (fresh,) = fixture.issued
        self.assertTrue(fresh.key._closed)
        self.assertTrue(fresh.value._closed)
        self.assertEqual(fixture.pager.status()["livePages"], 0)
        self.assertEqual(fixture.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_refused_optional_capture_delivers_original_complete_layer_bits(self):
        fixture = self._stage("connected-ordinary-fallback-handoff")
        expected, reserve = fixture.reference(), fixture.policy.reserve_ram

        def refused(size, purpose=""):
            if purpose == "exact prefix COW cache containers":
                self.assertEqual(len(fixture.issued), 1)
                raise MemoryError("optional cache capture refused")
            return reserve(size, purpose)

        with fixture.activate(), patch.object(fixture.policy, "reserve_ram", refused):
            (output,), returned = fixture.run()
        self.assertIs(returned, fixture.issued[0])
        self.assertTrue(pages.raw_equal(output, expected))
        self.assertFalse(returned.key._closed)
        self.assertFalse(returned.value._closed)
        returned.close()
        self.assertEqual(fixture.ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__":
    unittest.main()
