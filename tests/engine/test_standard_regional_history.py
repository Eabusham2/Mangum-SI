"""Tiny native16 history trials; no full decoder/brain construction or trainer."""
from __future__ import annotations

import importlib
import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.engine import test_standard_regional as fixture

H = importlib.import_module(fixture.PACKAGE + ".standard_regional_history")
Pressure, R = fixture.Pressure, fixture.R


class StandardHistoryCases(unittest.TestCase):
    module = fixture.StandardRegionalCases.module
    state = fixture.StandardRegionalCases.state
    keep = fixture.StandardRegionalCases.keep
    close = fixture.StandardRegionalCases.close
    def setUp(self):
        fixture.StandardRegionalCases.setUp(self)
        self.histories, self.sources = [], []
        self.addCleanup(self.close_history)
    def close_history(self):
        self.ledger.on_reserve = self.ledger.on_release = None
        self.ledger.release_fault = False
        for source in self.sources: source.close()
        for history in self.histories: history.close()
    def history(self, owner):
        value = H.StandardRegionalHistory(owner); self.histories.append(value); return value
    def source(self, owner, ids, **options):
        value = H.StandardRegionalSource(owner, torch.tensor([ids]), **options)
        self.sources.append(value); return value

    @torch.no_grad()
    def test_owned_blocks_resume_in_order_and_original_stop_discards_partial_work(self):
        owner = self.module(); history = self.history(owner)
        hidden = torch.tensor([[[.1, .2], [.3, -.1], [.2, .1]]])
        initial = self.source(owner, [1], generated_length=1)
        history.trial(initial, hidden[:, :1]).commit()
        original = history._root
        source = self.source(owner, [1, 3, 4], generated_length=3)
        consumed = []

        def blocks():
            consumed.append(0); yield 0, hidden[:, :2], None
            consumed.append(2); yield 2, hidden[:, 2:], None

        baseline = dict(self.ledger.held)
        stop = InterruptedError("original prefill Stop")
        paused = history.begin_trial_blocks(source, blocks())
        try:
            self.assertEqual(paused.advance(), 2)
            self.assertEqual(consumed, [0])
            self.assertIs(history._root, original)
            with self.assertRaisesRegex(RuntimeError, "active prefill blocks"):
                source.close()
            with self.assertRaises(InterruptedError) as stopped:
                paused.cancel(stop)
            self.assertIs(stopped.exception, stop)
            self.assertIs(history._root, original)
            self.assertEqual(consumed, [0])
            self.assertEqual(self.ledger.held, baseline)
        finally:
            paused.close()

        serial = history.trial_chunks(source, ((0, hidden[:, :2], None), (2, hidden[:, 2:], None)))
        paused = history.begin_trial_blocks(source, blocks())
        try:
            self.assertEqual(paused.advance(), 2)
            self.assertEqual(paused.advance(), 3)
            self.assertEqual(consumed, [0, 0, 2])
            self.assertIs(history._root, original)
            trial = paused.advance()
            try:
                for a, b in ((trial.readout, serial.readout), (trial.candidate.state.activity, serial.candidate.state.activity),
                        (trial.candidate.predecessor.activity, serial.candidate.predecessor.activity)):
                    self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
                self.assertIs(history._root, original)
                trial.commit()
                self.assertEqual((history.source_frontier, history.transition_frontier), (3, 3))
            finally:
                trial.close()
        finally:
            paused.close(); serial.close()

    @torch.no_grad()
    def test_shifted_kv_window_only_admits_new_actual_sources_and_retains_history(self):
        owner = self.module(); history = self.history(owner)
        first = self.source(owner, [1, 3, 4], generated_length=3)
        values = torch.tensor([[[.1, .2], [.3, -.1], [.2, .1]]])
        trial = history.trial(first, values); trial.commit()
        original = history._root.state.fork(); self.keep(original)
        shifted = self.source(owner, [3, 4, 5], generated_length=4, window_start=1)
        # Earlier KV interpretations may change during a real rebase, but
        # these admitted source positions must not be injected a second time.
        rebuilt = torch.tensor([[[99., -99.], [-66., 66.], [.4, -.1]]])
        expected, expected_state = owner.step(rebuilt[:, -1], original); self.keep(expected_state)
        next_trial = history.trial(shifted, rebuilt)
        self.assertTrue(torch.equal(next_trial.readout, expected))
        next_trial.commit()
        self.assertEqual((history.source_frontier, history.transition_frontier), (4, 4))
        self.assertTrue(torch.equal(history._root.state.activity, expected_state.activity))

    @torch.no_grad()
    def test_same_frontier_cue_rebind_reinterprets_without_double_admitting_text(self):
        owner = self.module(); history = self.history(owner)
        values = torch.tensor([[[.2, .1], [-.1, .3]]])
        trial = history.trial(self.source(owner, [1, 2], generated_length=2), values); trial.commit()
        before = history._root.predecessor.fork(); self.keep(before)
        cue = torch.tensor([[.5, -.2]])
        expected, expected_state = owner.step(values[:, -1], before, context=cue); self.keep(expected_state)
        prepared = self.source(owner, [1, 2], generated_length=2, cue=cue)
        revised = history.trial(prepared, values, context=cue[:, None].expand_as(values))
        self.assertTrue(torch.equal(revised.readout, expected)); revised.commit()
        self.assertEqual((history.source_frontier, history.transition_frontier), (2, 2))
        self.assertTrue(torch.equal(history._root.state.activity, expected_state.activity))

    @torch.no_grad()
    def test_private_fork_and_uncommitted_trial_cannot_change_accepted_activity(self):
        owner = self.module(); history = self.history(owner)
        values = torch.tensor([[[.2, .1]]])
        initial = history.trial(self.source(owner, [1], generated_length=1), values); initial.commit()
        baseline = history._root.state.activity.clone()
        fork = history.fork(); self.histories.append(fork)
        trial = fork.trial(self.source(owner, [1, 2], generated_length=2), values.expand(1, 2, 2)); trial.commit()
        self.assertEqual((history.source_frontier, fork.source_frontier), (1, 2))
        self.assertTrue(torch.equal(history._root.state.activity, baseline))
        discarded = history.trial(self.source(owner, [1, 3], generated_length=2), values.expand(1, 2, 2))
        discarded.close()
        self.assertEqual(history.source_frontier, 1)
        self.assertTrue(torch.equal(history._root.state.activity, baseline))

    @torch.no_grad()
    def test_mutated_source_or_learned_authority_refuses_publication_and_preserves_original_root(self):
        owner = self.module(); history = self.history(owner)
        source = self.source(owner, [1], generated_length=1)
        trial = history.trial(source, torch.ones(1, 1, 2))
        source.window[0, 0] = 7
        with self.assertRaises(ValueError): trial.commit()
        self.assertIsNone(history._root); trial.close()
        fresh = self.source(owner, [1], generated_length=1)
        trial = history.trial(fresh, torch.ones(1, 1, 2))
        owner.query.fill_ternary_(-1)
        with self.assertRaises(RuntimeError): trial.commit()
        self.assertIsNone(history._root); trial.close()

    @torch.no_grad()
    def test_pressure_leaves_original_frontier_and_postcommit_retirement_retains_owned_root(self):
        owner = self.module(); history = self.history(owner)
        source = self.source(owner, [1], generated_length=1)
        first = history.trial(source, torch.ones(1, 1, 2)); first.commit()
        original = history._root
        next_source = self.source(owner, [1, 2], generated_length=2)
        self.ledger.fail = "transition scratch"
        with self.assertRaises(Pressure): history.trial(next_source, torch.ones(1, 2, 2))
        self.assertIs(history._root, original); self.ledger.fail = None
        next_trial = history.trial(next_source, torch.ones(1, 2, 2))
        self.ledger.release_fault = True
        with self.assertRaises(R.StandardRegionalCleanupError) as raised: next_trial.commit()
        self.assertTrue(raised.exception.committed)
        self.assertEqual((history.source_frontier, history.transition_frontier), (2, 2))
        self.assertTrue(history._retired)
        self.ledger.release_fault = False
        history.close()

    @torch.no_grad()
    def test_internal_work_is_separate_from_real_token_admission(self):
        owner = self.module(); history = self.history(owner)
        first = history.trial(self.source(owner, [1], generated_length=1), torch.ones(1, 1, 2)); first.commit()
        more = history.trial(self.source(owner, [1], generated_length=1, internal_cycle=1), torch.ones(1, 1, 2)); more.commit()
        self.assertEqual((history.source_frontier, history.transition_frontier), (1, 2))
        with self.assertRaises(ValueError):
            history.trial(self.source(owner, [1], generated_length=1, internal_cycle=3), torch.ones(1, 1, 2))

    @torch.no_grad()
    def test_private_release_fault_keeps_every_candidate_in_exact_retry_owner(self):
        owner = self.module(); history = self.history(owner)
        source = self.source(owner, [1, 2], generated_length=2)
        self.ledger.release_fault = True
        with self.assertRaises(R.StandardRegionalCleanupError) as raised:
            history.trial(source, torch.ones(1, 2, 2))
        self.assertIs(raised.exception.retirement_owner, history)
        self.assertFalse(raised.exception.committed)
        self.assertIsNone(history._root)
        self.assertTrue(history._retired_work)
        self.ledger.release_fault = False
        history.close()

    @torch.no_grad()
    def test_exact_side_lane_is_admitted_once_without_replaying_old_text(self):
        owner = self.module(); history = self.history(owner)
        initial = history.trial(self.source(owner, [1, 2], generated_length=2), torch.ones(1, 2, 2)); initial.commit()
        proof = {"snapshotSha256": "a" * 64, "encodingSha256": "b" * 64, "contextRevision": "c" * 64}
        source = self.source(owner, [8, 9, 1, 2], generated_length=2, exact_count=2, exact_proof=proof)
        actual = history.trial(source, torch.ones(1, 4, 2)); actual.commit()
        self.assertEqual((history.source_frontier, history.transition_frontier), (2, 5))
        repeat = history.trial(source, torch.ones(1, 4, 2)); repeat.commit()
        self.assertEqual((history.source_frontier, history.transition_frontier), (2, 5))

    @torch.no_grad()
    def test_durable_history_restores_predecessor_then_continues_shifted_window(self):
        codec = importlib.import_module(fixture.PACKAGE + ".execution_state_codec")
        owner = self.module(); history = self.history(owner)
        original = history.trial(self.source(owner, [1, 2], generated_length=2), torch.ones(1, 2, 2)); original.commit()
        with tempfile.TemporaryDirectory(prefix="omni-standard-regional-history-") as directory:
            writer = codec.ExecutionStateWriter(directory)
            encoded = writer.encode(history)
            self.assertEqual(encoded["kind"], "standard-regional-history-v3")
            reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
            try:
                image = reader.decode(encoded)
                restored = image.bind_verified(owner); self.histories.append(restored)
                self.assertEqual((restored.source_frontier, restored.transition_frontier), (2, 2))
                self.assertTrue(torch.equal(restored._root.predecessor.activity, history._root.predecessor.activity))
                actual = self.source(owner, [2, 3], generated_length=3, window_start=1)
                values = torch.tensor([[[99., 99.], [.2, -.1]]])
                a, b = history.trial(actual, values), restored.trial(actual, values)
                self.assertTrue(torch.equal(a.readout, b.readout)); a.commit(); b.commit()
                self.assertTrue(torch.equal(restored._root.state.activity, history._root.state.activity))
            finally: reader.close()

    @torch.no_grad()
    def test_image_rejects_huge_frontier_and_raw_mutation_before_or_during_bind(self):
        owner = self.module(); history = self.history(owner)
        trial = history.trial(self.source(owner, [1], generated_length=1), torch.ones(1, 1, 2)); trial.commit()
        invalid = copy.deepcopy(history.record())
        invalid["root"]["sourceFrontier"] = 1 << 62
        invalid["root"]["state"]["position"] = 1 << 62
        invalid["root"]["predecessor"]["position"] = (1 << 62) - 1
        with self.assertRaisesRegex(ValueError, "chronology"): H.StandardRegionalHistoryImage(invalid)
        image = history.portable()
        self.addCleanup(image.close)
        source = image.record()["root"]["readout"]
        source.add_(1)
        with self.assertRaisesRegex(ValueError, "changed"): image.bind_verified(owner)
        second = history.portable(); self.addCleanup(second.close)
        target = second.record()["root"]["state"]["activity"]
        unchanged, original_version = target.clone(), target._version
        self.ledger.on_reserve = lambda _size, purpose: target.add_(1) if "restored private" in purpose else None
        try:
            with self.assertRaisesRegex(RuntimeError, "read-only"): second.bind_verified(owner)
        finally: self.ledger.on_reserve = None
        self.assertTrue(torch.equal(target, unchanged))

        # A genuine non-Torch write bypasses the dispatch fence and must be
        # detected by the fresh byte proof, not the tensor's version counter.
        alias = target.detach().numpy()
        writes = []
        def mutate_raw(_size, purpose):
            if "restored private" in purpose and not writes:
                alias.flat[0] += 1
                writes.append(purpose)
        self.ledger.on_reserve = mutate_raw
        try:
            with self.assertRaisesRegex(ValueError, "changed"): second.bind_verified(owner)
        finally: self.ledger.on_reserve = None
        self.assertEqual(len(writes), 1)
        self.assertFalse(torch.equal(target, unchanged))
        self.assertEqual(target._version, original_version)

    @torch.no_grad()
    def test_first_source_admission_rejects_raw_callback_mutation_under_prepaid_bounded_validation(self):
        owner = self.module(); window = torch.tensor([[1, 3]])
        charged = dict(self.ledger.held)
        def changed(_size, purpose):
            if "original regional source identities" in purpose: window.data[0, 0] = 7
        self.ledger.on_reserve = changed
        try:
            with self.assertRaisesRegex((ValueError, RuntimeError), "read-only|source changed during admission"):
                H.StandardRegionalSource(owner, window, generated_length=2)
        finally: self.ledger.on_reserve = None
        self.assertEqual(self.ledger.held, charged)
        self.assertTrue(torch.equal(window, torch.tensor([[1, 3]])))

    @torch.no_grad()
    def test_history_rejects_bool_protocol_versions_not_numeric_aliases(self):
        owner = self.module(); history = self.history(owner)
        trial = history.trial(self.source(owner, [1], generated_length=1), torch.ones(1, 1, 2)); trial.commit()
        for change in ("version", "geometry"):
            record = copy.deepcopy(history.record())
            if change == "version": record["version"] = True
            else: record["geometry"]["version"] = True
            with self.assertRaises(ValueError): H.StandardRegionalHistoryImage(record)

    @torch.no_grad()
    def test_empty_portable_image_keeps_prepaid_source_window_owned_until_exact_retirement(self):
        owner = self.module(); history = self.history(owner)
        image = history.portable(); self.addCleanup(image.close)
        history.close()
        self.assertEqual(owner._source_reader.references, 2)
        with self.assertRaisesRegex(RuntimeError, "source image readers"): owner.close()
        image.close()
        self.assertEqual(owner._source_reader.references, 1)
        owner.close()

    @torch.no_grad()
    def test_refused_source_window_allocation_retains_failed_release_in_actual_retry_owner(self):
        module = importlib.import_module(fixture.PACKAGE + ".standard_regional_tensor_read")
        policy = SimpleNamespace(reserve_ram=self.ledger.reserve)
        self.ledger.release_fault = True
        with patch.object(torch, "empty", side_effect=MemoryError("bounded source window refused")):
            with self.assertRaises(Pressure) as raised:
                module.StandardRegionalTensorReader.allocate(policy)
        self.assertIsInstance(raised.exception.operation_error, MemoryError)
        reader = raised.exception.retirement_owner
        self.assertIsInstance(reader, module.StandardRegionalTensorReader)
        self.assertTrue(self.ledger.held)
        self.ledger.release_fault = False
        reader.close()
        self.assertEqual(self.ledger.held, {})

    @torch.no_grad()
    def test_batched_column_hashes_preserve_existing_exact_identity_and_full_window_mutation_guard(self):
        owner = self.module()
        base = torch.arange(48, dtype=torch.long).reshape(4, 12)
        for value in (base, base[:, 1::2], base.transpose(0, 1)):
            self.assertEqual(owner._source_reader.column_digests(value),
                tuple(H._tensor_sha(value[:, index]) for index in range(value.shape[1])))
        source = H.StandardRegionalSource(owner, base, generated_length=12)
        self.sources.append(source)
        self.assertEqual(source.records, tuple(("text:%d" % index, H._tensor_sha(base[:, index])) for index in range(12)))
        source.validate()
        base.data[3, 11] = 999
        with self.assertRaisesRegex(ValueError, "source changed"): source.validate()


if __name__ == "__main__": unittest.main()
