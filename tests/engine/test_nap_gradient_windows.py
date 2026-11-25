"""Actual tiny native delayed-gradient components; no whole brain runs."""
import unittest
from unittest.mock import patch

import torch

from tests.engine import test_nap_gradients as T
from omni_core import nap_gradients as G
from omni_core import nap_gradient_windows as W
from omni_core.nap_gradient_windows import NapGradientWindow


class NapGradientWindowTests(unittest.TestCase):
    setUp = T.NapGradientTests.setUp
    close_owners = T.NapGradientTests.close_owners
    standard = T.NapGradientTests.standard
    ultra = T.NapGradientTests.ultra
    capture = T.NapGradientTests.capture
    values = T.NapGradientTests.values

    def test_standard_slow_sum_survives_fast_publication_and_only_updates_its_group(self):
        brain, _root, old, slow, fast = self.standard()
        objective = lambda: fast(slow(old(torch.ones((1, 2))))).sum()
        with NapGradientWindow(brain, (slow,), learning_rate=100.) as pending:
            first = self.capture(brain, (slow, fast), objective)
            receipt = pending.add(first)
            self.assertEqual(receipt["observationCount"], 1)
            with NapGradientWindow(brain, (fast,), learning_rate=100.) as fast_window:
                fast_window.add(first)
                self.assertTrue(fast_window.apply().changed)
            second = self.capture(brain, (slow, fast), objective)
            self.assertNotEqual(first.source_sha256, second.source_sha256)
            pending.add(second)
            fast_before = tuple(value.clone() for value in fast.authoritative_packed_tensors())
            original_before = tuple(value.clone() for value in old.authoritative_packed_tensors())
            result = pending.apply()
            self.assertTrue(result.applied)
            self.assertTrue(result.changed)
            self.assertEqual(result.observations, 2)
            self.assertEqual(len(result.accumulated_sources_sha256), 64)
            self.assertEqual(len(result.accumulated_gradient_sha256), 64)
            expected = torch.tensor(self.values(first)[("0.1", "weight")]) + torch.tensor(self.values(second)[("0.1", "weight")])
            self.assertTrue(torch.equal(torch.tensor(self.values(result)[("0.1", "weight")]), expected))
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(fast_before, fast.authoritative_packed_tensors())))
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(original_before, old.authoritative_packed_tensors())))
            with self.assertRaisesRegex(RuntimeError, "lifetime"):
                pending.apply()

    def test_ultra_slow_sum_survives_fast_update_with_native_snapshot_publication(self):
        brain, _root, old, slow, fast = self.ultra()
        objective = lambda: fast(slow(old(torch.ones((1, 2))))).sum() * .1
        with NapGradientWindow(brain, (slow,), learning_rate=1.) as pending:
            first = self.capture(brain, (slow, fast), objective)
            pending.add(first)
            with NapGradientWindow(brain, (fast,), learning_rate=1.) as fast_window:
                fast_window.add(first)
                fast_window.apply()
            second = self.capture(brain, (slow, fast), objective)
            pending.add(second)
            old_before, fast_before = old.owner.get_extra_state(), fast.owner.get_extra_state()
            result = pending.apply()
            self.assertTrue(result.applied)
            self.assertEqual(result.observations, 2)
            self.assertEqual(old.owner.get_extra_state(), old_before)
            self.assertEqual(fast.owner.get_extra_state(), fast_before)
            expected = torch.tensor(self.values(first)[("a", "weight")]) + torch.tensor(self.values(second)[("a", "weight")])
            self.assertTrue(torch.equal(torch.tensor(self.values(result)[("a", "weight")]), expected))

    def test_unissued_foreign_closed_duplicate_and_tampered_records_are_rejected(self):
        brain, _root, old, slow, fast = self.standard()
        objective = lambda: fast(slow(old(torch.ones((1, 2))))).sum()
        with NapGradientWindow(brain, (slow,), learning_rate=1.) as pending:
            with G.NapGradientRecord(self.policy, self.directory.name, (("0.1", "weight", 2),), "a" * 64, 2 ** 20) as forged:
                forged._add("0.1", "weight", 0, torch.ones(2, dtype=torch.float64))
                forged._seal(loss=1., terms=1, applied=False)
                with self.assertRaisesRegex(ValueError, "issued native capture"):
                    pending.add(forged)
            first = self.capture(brain, (slow, fast), objective)
            pending.add(first)
            with self.assertRaisesRegex(ValueError, "same issued observation"):
                pending.add(first)
            second = self.capture(brain, (slow, fast), objective)
            second.close()
            with self.assertRaisesRegex(ValueError, "issued native capture"):
                pending.add(second)
            third = self.capture(brain, (slow, fast), objective)
            third._db.execute("UPDATE gradients SET value=zeroblob(length(value))")
            with self.assertRaisesRegex(ValueError, "issued native capture"):
                pending.add(third)
            other, _, other_old, other_slow, other_fast = self.standard()
            foreign = self.capture(other, (other_slow,), lambda: other_fast(other_slow(other_old(torch.ones((1, 2))))).sum())
            with self.assertRaisesRegex(ValueError, "issued native capture"):
                pending.add(foreign)
            self.assertEqual(pending.observations, 1)

    def test_failed_add_rolls_back_entire_observation_before_retry(self):
        brain, _root, old, slow, fast = self.standard()
        capture = self.capture(brain, (slow, fast), lambda: fast(slow(old(torch.ones((1, 2))))).sum())
        with NapGradientWindow(brain, (slow,), learning_rate=1.) as pending:
            original = pending._record._add
            def interrupted(*args):
                original(*args)
                raise InterruptedError("Stop during accumulation")
            with patch.object(pending._record, "_add", side_effect=interrupted), self.assertRaises(InterruptedError):
                pending.add(capture)
            self.assertEqual(pending.observations, 0)
            self.assertEqual(pending._record._db.execute("SELECT COUNT(*) FROM gradients").fetchone()[0], 0)
            pending.add(capture)
            self.assertEqual(pending.apply().observations, 1)

    def test_slow_source_change_is_not_normalized_away(self):
        brain, _root, old, slow, fast = self.standard()
        capture = self.capture(brain, (slow, fast), lambda: fast(slow(old(torch.ones((1, 2))))).sum())
        with NapGradientWindow(brain, (slow,), learning_rate=1.) as pending:
            pending.add(capture)
            slow.fill_ternary_(-1)
            with self.assertRaisesRegex(ValueError, "source contacts"):
                pending.apply()

    def test_control_change_without_weight_change_is_rejected(self):
        brain, _root, old, slow, fast = self.standard()
        capture = self.capture(brain, (slow, fast), lambda: fast(slow(old(torch.ones((1, 2))))).sum())
        with NapGradientWindow(brain, (slow,), learning_rate=1.) as pending:
            pending.add(capture)
            before = brain.parameter_checksum()
            slow.online_learning_rate = .25
            self.assertEqual(brain.parameter_checksum(), before)
            with self.assertRaisesRegex(ValueError, "controls"):
                pending.apply()

    def test_pending_spill_is_owned_and_stop_before_publication_preserves_it(self):
        self.policy.force_spill = True
        brain, _root, old, slow, fast = self.standard()
        capture = self.capture(brain, (slow,), lambda: fast(slow(old(torch.ones((1, 2))))).sum())
        stopped = False
        with NapGradientWindow(brain, (slow,), learning_rate=100., cancelled=lambda: stopped) as pending:
            pending.add(capture)
            capture.close()
            before = brain.parameter_checksum()
            self.assertTrue(any(path.exists() for path in self.policy.files))
            stopped = True
            with self.assertRaises(InterruptedError): pending.apply()
            self.assertEqual(brain.parameter_checksum(), before)
            self.assertEqual(pending.observations, 1)
            stopped = False
            self.assertTrue(pending.apply().changed)
        self.assertTrue(all(not path.exists() for path in self.policy.files))

    def test_postpublication_receipt_failure_cannot_repeat_native_update(self):
        brain, _root, old, slow, fast = self.standard()
        capture = self.capture(brain, (slow,), lambda: fast(slow(old(torch.ones((1, 2))))).sum())
        with NapGradientWindow(brain, (slow,), learning_rate=100.) as pending:
            pending.add(capture)
            original = G._selected_sha256
            def fail_after_publication(*args, **kwargs):
                if pending._record.applied:
                    raise RuntimeError("receipt fingerprint failed")
                return original(*args, **kwargs)
            with patch.object(G, "_selected_sha256", side_effect=fail_after_publication):
                with self.assertRaisesRegex(RuntimeError, "receipt fingerprint failed") as failure:
                    pending.apply()
            self.assertTrue(failure.exception.nap_native_update_committed)
            with self.assertRaisesRegex(RuntimeError, "lifetime"):
                pending.apply()

    def test_wide_standard_row_uses_rcc_staging_and_bounded_transfers(self):
        with T.M.native_packed_initialization(torch.Generator().manual_seed(5)):
            projection = T.M.PackedAdaptiveBitLinear(400, 1, bias=False)
        projection.fill_ternary_(1)
        root = T.nn.ModuleList((projection,))
        brain = T.SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: T.standard_checksum(root))
        capture = self.capture(brain, (projection,), lambda: projection(torch.ones((1, 400))).sum())
        with NapGradientWindow(brain, (projection,), learning_rate=100.) as pending:
            pending.add(capture)
            reserve = self.policy.reserve_ram
            def deny_row(count, purpose):
                if "full-row staging" in purpose:
                    raise T.NeuralStateResourcePause("actual test row admission denied", {"memoryPressure": True})
                return reserve(count, purpose)
            before = brain.parameter_checksum()
            with patch.object(G, "_WINDOW", 8192), patch.object(self.policy, "reserve_ram", side_effect=deny_row):
                with self.assertRaises(T.NeuralStateResourcePause): pending.apply()
            self.assertEqual(brain.parameter_checksum(), before)
            with patch.object(G, "_WINDOW", 8192), patch.object(W, "_read", wraps=W._read) as reads:
                record = pending.apply()
            self.assertTrue(record.changed)
            self.assertGreaterEqual(len(reads.call_args_list), 2)
            self.assertTrue(all(call.args[4] <= 256 for call in reads.call_args_list))

    def test_parallel_native_contacts_receive_the_same_endpoint_gradient_once(self):
        brain, _root, _old, selected, _fast = self.standard()
        selected.add_parallel_connection_(0, 0, sign=1, strength=1)
        capture = self.capture(brain, (selected,), lambda: -selected(torch.ones((1, 2))).sum())
        with NapGradientWindow(brain, (selected,), learning_rate=100.) as window:
            window.add(capture)
            window.apply()
        parallel = list(selected.iter_parallel_connection_records())
        self.assertEqual(len(parallel), 1)
        self.assertEqual(parallel[0][4] & 15, 1)  # native16 strength=2, not 3 from duplicate credit.
        brain, _root, _old, selected, _fast = self.ultra(parallel=True)
        capture = self.capture(brain, (selected,), lambda: -selected(torch.ones((1, 2))).sum())
        with NapGradientWindow(brain, (selected,), learning_rate=1.) as window:
            window.add(capture)
            window.apply()
        self.assertEqual(selected.owner.matrix.contact(0, 0).weight, 2)
        self.assertEqual([contact.weight for contact in selected.owner.matrix.parallel.iter_contacts()], [2])

    def test_actual_standard_clock_captures_once_and_publishes_fast_and_slow_groups(self):
        from omni_core import nap_timescales as C
        from omni_core.nap_core_targets import select_nap_core_targets
        with T.M.native_packed_initialization(torch.Generator().manual_seed(9)):
            root = T.nn.Module()
            root.context = T.M.PackedAdaptiveBitLinear(2, 2, bias=False)
            root.feed_forward = T.M.SwiGLU(2, 2)
        for projection in (root.context, root.feed_forward.up, root.feed_forward.down):
            projection.fill_ternary_(1)
        brain = T.SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), decoder=root, counters={"training_steps": 0})
        targets = select_nap_core_targets(brain)
        fast = [index for index, (name, _value) in enumerate(targets) if name == "decoder.context"]
        slow = [index for index, (name, _value) in enumerate(targets) if name.startswith("decoder.feed_forward.")]
        groups = ({"groupId": "fast", "period": 1, "targetIndices": fast},
            {"groupId": "slow", "period": 2, "targetIndices": slow})
        # This synthetic operator component has no conversation/history. Only
        # that unrelated source-ledger seam is inert; target selection,
        # observation clock, captures, accumulation and commits are all real.
        with patch.object(C, "require_brain_source_fence", return_value=None), C.NapObservationClock(
                brain, targets, groups, clock_id="component-clock", role="candidate", learning_rate=100.) as clock:
            for _ in range(4):
                clock.observe(lambda: root.feed_forward(root.context(torch.ones((1, 2)))).sum(),
                    phase="dream-sft", source_sha256="c" * 64)
            result = clock.finish()
        self.assertEqual(result["observations"], 4)
        self.assertEqual(brain.counters["training_steps"], 6)
        fast_commits = [row for row in result["commits"] if row["groupId"] == "fast"]
        slow_commits = [row for row in result["commits"] if row["groupId"] == "slow"]
        self.assertEqual([row["lastObservation"] for row in fast_commits], [1, 2, 3, 4])
        self.assertEqual([row["lastObservation"] for row in slow_commits], [2, 4])
        self.assertEqual([row["observationCount"] for row in slow_commits], [2, 2])
        self.assertTrue(all(row["nativeUpdate"]["applied"] and not row["partialFlush"] for row in result["commits"]))
        self.assertTrue(all(len(row["accumulatedGradientSha256"]) == 64 for row in result["commits"]))
        self.assertFalse(any("nap_levels" in name for name, _module in root.named_modules()))


class BasicNapGradientWindowTests(unittest.TestCase):
    setUpClass = classmethod(T.BasicNapGradientTests.setUpClass.__func__)
    retire_native = classmethod(T.BasicNapGradientTests.retire_native.__func__)
    setUp = T.BasicNapGradientTests.setUp
    retire_scratch = T.BasicNapGradientTests.retire_scratch
    pager = T.BasicNapGradientTests.pager
    bind_activity = T.BasicNapGradientTests.bind_activity
    born = T.BasicNapGradientTests.born
    matrix = T.BasicNapGradientTests.matrix
    raw = staticmethod(T.BasicNapGradientTests.raw)
    fixture = T.BasicNapGradientTests.fixture

    def test_basic_delayed_real_groups_need_no_fabricated_forward_binding(self):
        domain, brain, old, slow, fast = self.fixture()
        objective = lambda: fast(slow(old(torch.ones((2, 2))))).sum() * 1000
        with NapGradientWindow(brain, (slow,), learning_rate=1.) as pending:
            with G.nap_gradient_step(brain, (slow, fast), objective, apply=False, learning_rate=1.) as first:
                pending.add(first)
                with NapGradientWindow(brain, (fast,), learning_rate=1.) as fast_window:
                    fast_window.add(first)
                    fast_window.apply()
            with G.nap_gradient_step(brain, (slow, fast), objective, apply=False, learning_rate=1.) as second:
                pending.add(second)
            original, fast_before = old._digests(), fast._digests()
            head = domain._learning_head[0]
            from omni_core.basic_learning import BasicLearningStep
            with patch.object(BasicLearningStep, "retain_binding",
                    side_effect=AssertionError("delayed import fabricated a new causal forward binding")):
                result = pending.apply()
            self.assertTrue(result.applied)
            self.assertEqual(result.observations, 2)
            self.assertEqual(domain._learning_head[0], head + 1)
            self.assertEqual(old._digests(), original)
            self.assertEqual(fast._digests(), fast_before)
            self.assertIsNone(domain._learning_step)


if __name__ == "__main__": unittest.main()
