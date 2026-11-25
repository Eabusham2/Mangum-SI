"""Actual RAM-only leases and typed Standard prefix replay; never a brain.

Only the tiny test prefix operators and their clock are synthetic. Tests
of the real execution arm prove ownership and exactness, not throughput.
"""
from __future__ import annotations

from contextvars import copy_context
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_prefix_feature_bank as feature
from . import test_standard_regional as standard


def native(name):
    return importlib.import_module(standard.PACKAGE + "." + name)


class _Marker:
    def __init__(self, failure=None): self.closed, self.failure = 0, failure
    def close(self):
        self.closed += 1
        error, self.failure = self.failure, None
        if error is not None: raise error


class _ComponentRoot(SimpleNamespace):
    """Weak-referenceable test owner for the real whole-wave byte adapter."""


class BestWorkPrefixIsolationCases(unittest.TestCase):
    def test_trial_resident_limit_refuses_before_considering_the_live_page_for_reclaim(self):
        source = torch.arange(16, dtype=torch.float32)
        self.pager.resident_budget_bytes = source.numel() * source.element_size()
        key = self.pager.save_page(source)
        self.addCleanup(self.pager.release_page, key)
        live = self.pager._pages[key]
        def run(brain):
            with self.P.isolated_best_work_prefix_scope(brain) as scope:
                self.assertIsNotNone(scope)
                with patch.object(self.pager, "_demote_for_pressure", wraps=self.pager._demote_for_pressure) as reclaim:
                    with self.assertRaises(self.O.NeuralStateResourcePause):
                        self.pager.save_page(source + 1)
                reclaim.assert_not_called()
                self.assertIs(self.pager._pages[key], live)
                self.assertTrue(torch.equal(self.pager.read_page(key), source))
                self.assertEqual(len(self.pager._pages), 1)
        self.P.request_prefix_reuse(run)(self.brain)

    def setUp(self):
        self.P, self.O, self.D = (native(name) for name in
            ("exact_prefix_reuse", "offload", "persistent_prefix_reuse"))
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="omni-private-prefix-wave-")))
        self.ledger = native("shared_resource_ledger").SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = self.O.ResourcePolicy(self.root, execution_device="cpu", include_accelerator_memory=False,
            shared_ledger=self.ledger, device_resource_settings={"version": 1, "allocations": [],
                "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []})
        status = self.policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("Real bounded RAM quota is unavailable on this host")
        self.pager = native("working_attention_paging").WorkingAttentionPager(self.root / "pages",
            resident_budget_bytes=2 * self.O.MIB, scratch_budget_bytes=0, device_tile_budget_bytes=128 * 1024,
            resource_policy=self.policy, page_tokens=4)
        self.addCleanup(self.pager.close)
        self.brain = _ComponentRoot(device=torch.device("cpu"), resource_policy=self.policy,
            working_attention_pager=self.pager, engine_path=self.root, decoder=object())

    def test_nested_and_closed_receipts_keep_parent_catalog_and_disk_bank_invisible(self):
        P, D, brain = self.P, self.D, self.brain
        live = _Marker()
        brain.__dict__[D._SLOT] = live
        ops = SimpleNamespace(brain=brain)

        def run(_brain):
            parent = P._REQUEST.get()
            parent.entry = _Marker()
            metadata, managed = P._checkout_policy_code(parent)
            self.assertTrue(managed)
            parent.code_metadata = metadata
            metadata.admit(self.policy, 4096)
            inherited_members = (brain, (object(),))
            marker = P._WAVE.set(inherited_members)
            try:
                with P.isolated_best_work_prefix_scope(brain) as outer:
                    self.assertTrue(outer.ram_only)
                    self.assertIsNone(P._WAVE.get())
                    self.assertTrue(P.best_work_prefix_scope_available(brain))
                    with P.isolated_best_work_prefix_scope(brain) as trial:
                        self.assertIs(P._REQUEST.get(), trial)
                        P._metadata_callbacks_clear(trial, (), (), ())
                        self.assertIsNotNone(trial.code_metadata)
                        self.assertIsNot(trial.code_metadata, metadata)
                        self.assertIs(self.policy._exact_prefix_code_catalog, metadata)
                        with patch.object(D, "_prefix_index_hint_root", side_effect=AssertionError("disk discovery")):
                            self.assertIsNone(D._bank(ops, create=True))
                            self.assertFalse(D.may_have_pure_records(brain))
                            self.assertIsNone(D.restore_persistent_prefix(ops, features=True))
                            self.assertIsNone(D.get_pure_record(ops, None, None, None))
                            self.assertIsNone(D.remember_persistent_prefix(ops, None))
                            self.assertFalse(D.put_pure_record(ops, None, None, None, None,
                                compute_ns=1, setup_ns=0, validate_source=None))
                            self.assertEqual(D.retire_persistent_prefixes(brain), 0)
                            with self.assertRaisesRegex(RuntimeError, "cannot erase"):
                                D.erase_persistent_prefixes(brain)
                        trial.close()
                        self.assertTrue(P.best_work_prefix_trial_active())
                        self.assertFalse(P.reclaim_optional_prefixes(self.policy))
                        self.assertFalse(P.retire_policy_code_metadata(self.policy))
                        with patch.object(self.policy, "status", return_value={"memoryPressure": True}), \
                                patch.object(native("cooperative_projection"), "reclaim_optional_cpu_row_workers",
                                    side_effect=AssertionError("live CPU stack retirement")), \
                                patch.object(native("ultra_packed_tile_cache"), "reclaim_optional_packed_tiles",
                                    side_effect=AssertionError("live packed cache retirement")):
                            with self.assertRaises(self.O.NeuralStateResourcePause):
                                self.policy.reserve_ram(4, "late receipt pressure")
                        for spill in (lambda: self.policy.allocate_spill_file(4, "trial", ".activity"),
                                      lambda: self.policy.reserve_spill(4, "trial")):
                            with self.assertRaisesRegex(self.O.NeuralStateResourcePause, "cannot spill"):
                                spill()
                    self.assertIs(P._REQUEST.get(), outer)
                    self.assertIsNone(P._WAVE.get())
                self.assertIs(P._REQUEST.get(), parent)
                self.assertIs(P._WAVE.get(), inherited_members)
                self.assertIs(parent.code_metadata, metadata)
                self.assertEqual(parent.entry.closed, 0)
                self.assertIs(brain.__dict__[D._SLOT], live)
                self.assertEqual(live.closed, 0)
            finally:
                P._WAVE.reset(marker)

        P.request_prefix_reuse(run)(brain)

    def test_request_copied_to_another_thread_or_changed_policy_gets_no_scope(self):
        def run(_brain):
            results = []
            copied = copy_context()
            worker = threading.Thread(target=lambda: copied.run(
                lambda: results.append(self.P.best_work_prefix_scope_available(self.brain))))
            worker.start(); worker.join(timeout=2)
            self.assertEqual(results, [False])
            self.policy.device_resources.settings["allowStorageSpill"] = True
            with self.P.isolated_best_work_prefix_scope(self.brain) as denied: self.assertIsNone(denied)
            self.policy.device_resources.settings["allowStorageSpill"] = False
            self.pager.reclaim_packed = lambda *_args: self.fail("no manual trial rebalancing")
            self.assertFalse(self.P.best_work_prefix_scope_available(self.brain))

        self.P.request_prefix_reuse(run)(self.brain)

    def test_stop_preserves_exact_cleanup_failure_without_polluting_parent_entry(self):
        P, brain = self.P, self.brain
        cleanup, stop = OSError("trial release lost ACK"), InterruptedError("original trial stop")
        held = _Marker(cleanup)

        def run(_brain):
            parent = P._REQUEST.get()
            parent.entry = _Marker()
            with self.assertRaises(InterruptedError) as raised:
                with P.isolated_best_work_prefix_scope(brain) as private:
                    private.entry = held
                    raise stop
            self.assertIs(raised.exception, stop)
            self.assertIs(stop.best_work_cleanup_error, cleanup)
            self.assertIs(brain._best_work_retirements[0], stop.best_work_retirement_owner)
            self.assertEqual(held.closed, 1)
            self.assertEqual(parent.entry.closed, 0)
            self.assertIs(P._REQUEST.get(), parent)
            native("best_work_cleanup").retry_best_work_retirements(brain)
            self.assertEqual(held.closed, 2)
            self.assertFalse(hasattr(brain, "_best_work_retirements"))

        P.request_prefix_reuse(run)(brain)

    def test_real_standard_prefix_arm_reuses_bytes_but_not_invocations_or_durable_state(self):
        # A prior device review can load the optional packed operators.
        # Their original definitions must not invalidate this CPU proof.
        native("optional_packed_kernels")
        native("basic_optional_kernels")
        fixture = feature.StandardFeatureBankCases()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.pager.close()
        fixture.pager = fixture.decoder.working_attention_pager = self.pager
        fixture.decoder.standard_regional.working_pager = self.pager
        fixture.decoder.global_workspace.pager = self.pager
        for block in fixture.decoder.blocks: block.pager = self.pager
        fixture.brain = self.brain
        self.brain.decoder = fixture.decoder
        live = _Marker()
        self.brain.__dict__[self.D._SLOT] = live

        def ready(branch):
            original, activity = fixture.prepare(branch=branch)
            with original.invocation.activate():
                actual = fixture.R.NativeForwardRequest(fixture.decoder, original.window, original.cue,
                    None, use_cache=True, prefix_coordinates=(0, 0, None))
            fixture.requests.append(actual)
            return actual, activity

        def run(_brain):
            reference, baseline = ready("original")
            reference.run(lambda: False)
            expected_logits, expected_state = fixture.consume(reference, baseline)
            first, left = ready("first"); second, right = ready("second")
            executor = fixture.W.BestWorkWaveExecutor(self.brain, flags=None, cancelled=lambda: False)
            with self.P.isolated_best_work_prefix_scope(self.brain) as scope:
                before = fixture.decoder.embedding.calls
                requests = first, second
                expected = executor._prefix_cohorts(requests)
                self.assertEqual(expected, ((0, 1), ((0, 1),)))
                result = executor._run_prefix_data(requests, expected, scope)
                self.assertEqual(result["prefixDataHits"], 1)
                self.assertEqual(fixture.decoder.embedding.calls - before, 8)
                self.assertIsNot(first.invocation, second.invocation)
                self.assertEqual((left.history.source_frontier, right.history.source_frontier), (0, 0))
                scope.close()
            for request, activity in ((first, left), (second, right)):
                logits, state = fixture.consume(request, activity)
                self.assertTrue(torch.equal(logits, expected_logits))
                for field in ("activity", "recentInput", "branches"):
                    self.assertTrue(torch.equal(state[field], expected_state[field]))
            self.assertEqual((left.history.source_frontier, right.history.source_frontier), (32, 32))
            self.assertIs(self.brain.__dict__[self.D._SLOT], live)
            self.assertEqual(live.closed, 0)
            self.assertFalse(self.pager.directory.exists())

        with patch.object(fixture.F, "_prefix_controls", lambda _decoder: ("tiny-native-test-operators",)), \
                patch.object(self.P, "_clock_ns", fixture.clock):
            self.P.request_prefix_reuse(run)(self.brain)


if __name__ == "__main__": unittest.main()
