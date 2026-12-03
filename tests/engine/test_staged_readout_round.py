"""Genuine tiny native16 source/fork components; no model constructors."""
from __future__ import annotations

import gc
import importlib
import struct
import threading
import unittest
import weakref
from unittest.mock import patch

import torch

from . import test_standard_regional as F


G = importlib.import_module(F.PACKAGE + ".standard_regional_generation")
I = importlib.import_module(F.PACKAGE + ".generation_invocation")
R = importlib.import_module(F.PACKAGE + ".generation_forward")
S = importlib.import_module(F.PACKAGE + ".staged_readout")
P = importlib.import_module(F.PACKAGE + ".staged_readout_projection")
H = importlib.import_module(F.PACKAGE + ".generation_history")
C = importlib.import_module(F.PACKAGE + ".packed_connections")
W = importlib.import_module(F.PACKAGE + ".staged_readout_round")
SAMPLING = importlib.import_module(F.PACKAGE + ".native_token_sampling")
UTF8 = importlib.import_module(F.PACKAGE + ".utf8_text_boundary")


class BenchmarkSourceCases(unittest.TestCase):
    def test_benchmarks_keep_constructor_free_original_resource_and_module_bindings(self):
        import ast
        from pathlib import Path

        directory = Path(__file__).parent / "tools"
        for name in ("benchmark_staged_readout.py", "benchmark_pure_generation_delta.py"):
            tree = ast.parse((directory / name).read_text())
            calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
            self.assertFalse(any(isinstance(call.func, ast.Attribute)
                and call.func.attr == "OmniDecoder" for call in calls), name)
            self.assertFalse(any(isinstance(node, ast.ImportFrom)
                and node.module == "unittest.mock" for node in ast.walk(tree)), name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    self.assertFalse(any(isinstance(target, ast.Attribute)
                        and target.attr in {"reserve_ram", "reserve"}
                        for target in node.targets), name)
            if name == "benchmark_staged_readout.py":
                shells = [call for call in calls if isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name) and call.func.value.id == "object"
                    and call.func.attr == "__new__" and len(call.args) == 1
                    and isinstance(call.args[0], ast.Attribute) and call.args[0].attr == "OmniDecoder"]
                self.assertEqual(len(shells), 1)


class PendingStandardContinuationCases(unittest.TestCase):
    module = F.StandardRegionalCases.module
    decoder_shell = F.StandardRegionalCases.decoder_shell
    close = F.StandardRegionalCases.close

    def setUp(self):
        # Reuse actual tiny operators/ledger without the older fixture's
        # global thread-setting convenience; no model/decoder constructor.
        self.ledger, self.modules, self.states = F.Ledger(), [], []
        self.frames, self.caches, self.activities = [], [], []
        self.addCleanup(self.close)
        self.addCleanup(self.close_sources)
        self.decoder = self.decoder_shell(); self.decoder.standard_regional = self.module(); self.decoder.eval()

    def close_sources(self):
        self.ledger.on_reserve = self.ledger.on_release = None
        self.ledger.release_fault = False
        for cache in self.caches:
            if cache is not None: cache.close()
        self.caches.clear()
        cache = None
        for activity in reversed(self.activities): activity.close()
        for frame in reversed(self.frames): frame.close_ultra_activity()
        F.gc.collect()
        H.retry_generation_history_cleanup()

    def frame(self, *, restored=None):
        value = I.GenerationInvocation(((name, module) for name, module in self.decoder.named_modules()
            if isinstance(module, I.GenerationMetadataOwner)), restored=restored)
        self.frames.append(value); return value

    @torch.no_grad()
    def pending(self, frame, tokens=(1, 3)):
        with frame.activate():
            activity = G.invocation_activity(self.decoder)
            window = torch.tensor([tokens], dtype=torch.long)
            activity.prepare(window, generated_length=len(tokens))
            _logits, cache = self.decoder._generation_step_bounded(window, None, None)
            self.caches.append(cache)
            return activity, self.decoder.last_generation_neural_state

    @torch.no_grad()
    def test_actual_pending_successor_runs_in_a_genuine_frame_without_selecting_parent(self):
        original = self.frame()
        activity, state = self.pending(original)
        trial, predecessor = activity.pending, activity.history._root
        before = tuple((name, tensor.clone()) for name, tensor in self.decoder.standard_regional.named_buffers())
        with original.activate():
            successor = activity.fork_pending(trial); self.activities.append(successor)
        self.assertFalse(trial.committed); self.assertIs(activity.history._root, predecessor)
        self.assertEqual((activity.history.source_frontier, successor.history.source_frontier), (0, 2))
        names = {name: {} for name, module in self.decoder.named_modules() if isinstance(module, I.GenerationMetadataOwner)}
        names[""][G.ACTIVITY_FIELD] = successor
        private = self.frame(restored=names)
        with private.activate():
            current = G.invocation_activity(self.decoder)
            window = torch.tensor([[1, 3, 4]], dtype=torch.long)
            current.prepare(window, generated_length=3)
            request = R.NativeForwardRequest(self.decoder, window, None, None, use_cache=False)
            try:
                request.run(lambda: False)
                _logits, cache, next_state = request.take()
                if cache is not None: self.caches.append(cache)
                self.assertEqual(current.history.source_frontier, 2)
                self.assertEqual(current.pending.candidate.source_frontier, 3)
                self.assertIs(next_state._standard_regional_trial, current.pending)
            finally: request.close()
        self.assertFalse(trial.committed); self.assertEqual(activity.history.source_frontier, 0)
        with original.activate(): G.commit_generation_result(state)
        self.assertTrue(trial.committed); self.assertEqual(activity.history.source_frontier, 2)
        for name, value in before:
            self.assertTrue(torch.equal(value, dict(self.decoder.standard_regional.named_buffers())[name]))

    @torch.no_grad()
    def test_foreign_closed_and_wrong_invocation_trials_cannot_supply_continuation(self):
        frame = self.frame(); activity, state = self.pending(frame)
        trial = activity.pending
        with self.assertRaisesRegex(ValueError, "invocation-owned"):
            activity.fork_pending(trial)
        other = self.frame(); other_activity, _ = self.pending(other, (1, 4))
        with frame.activate():
            with self.assertRaises(ValueError): activity.fork_pending(other_activity.pending)
            with self.assertRaises(ValueError): activity.fork_pending(None)
            G.commit_generation_result(state)
            with self.assertRaises(ValueError): activity.fork_pending(trial)

    @torch.no_grad()
    def test_changed_learned_source_rejects_without_selecting_pending_parent(self):
        frame = self.frame(); activity, _ = self.pending(frame)
        trial, original = activity.pending, activity.history._root
        layer = next(module for module in self.decoder.standard_regional.modules()
            if type(module) is F.N.PackedAdaptiveBitLinear)
        layer.fill_ternary_(-1)
        with frame.activate():
            with self.assertRaisesRegex(ValueError, "learned authority"):
                activity.fork_pending(trial)
        self.assertIs(activity.history._root, original); self.assertFalse(trial.committed)

    @torch.no_grad()
    def test_unprepared_successor_omits_only_dead_old_source_admission_and_needs_actual_prepare(self):
        original = self.frame(); activity, state = self.pending(original)
        trial, original_root = activity.pending, activity.history._root
        prepared_cost, unprepared_cost = [], []
        with original.activate():
            self.ledger.on_reserve = lambda size, purpose: prepared_cost.append((size, purpose))
            prepared = activity.fork_pending(trial); self.activities.append(prepared)
            self.ledger.on_reserve = lambda size, purpose: unprepared_cost.append((size, purpose))
            unprepared = activity.fork_pending_unprepared(trial); self.activities.append(unprepared)
            self.ledger.on_reserve = None
        old_source = [entry for entry in prepared_cost if entry[1] == "Standard independent original source identity fork"]
        self.assertEqual(len(old_source), 1)
        self.assertEqual(unprepared_cost, [entry for entry in prepared_cost if entry not in old_source])
        self.assertIsNotNone(prepared.source)
        self.assertIsNone(unprepared.source)
        self.assertEqual(GenuineStandardReadoutRoundCases.fingerprint(prepared.history.record()),
            GenuineStandardReadoutRoundCases.fingerprint(unprepared.history.record()))
        self.assertIs(activity.history._root, original_root)
        self.assertFalse(trial.committed)
        names = {name: {} for name, module in self.decoder.named_modules() if isinstance(module, I.GenerationMetadataOwner)}
        child = self.frame(restored=names)
        child.state_for(self.decoder)[G.ACTIVITY_FIELD] = unprepared
        with child.activate():
            window = torch.tensor([[1, 3, 4]], dtype=torch.long)
            with self.assertRaisesRegex(RuntimeError, "exact prepared source"):
                G.generation_step(self.decoder, window, None, None)
            unprepared.prepare(window, generated_length=3)
            request = R.NativeForwardRequest(self.decoder, window, None, None, use_cache=True)
            try:
                request.run(lambda: False)
                _logits, cache, next_state = request.take(); self.caches.append(cache)
                self.assertIs(next_state._standard_regional_trial, unprepared.pending)
                self.assertEqual(unprepared.pending.candidate.source_frontier, 3)
            finally: request.close()
        self.assertFalse(trial.committed)
        with original.activate(): G.commit_generation_result(state)
        self.assertTrue(trial.committed)


class DeferredStandardReadoutCases(unittest.TestCase):
    module = PendingStandardContinuationCases.module
    decoder_shell = PendingStandardContinuationCases.decoder_shell
    close = PendingStandardContinuationCases.close
    setUp = PendingStandardContinuationCases.setUp
    close_sources = PendingStandardContinuationCases.close_sources
    frame = PendingStandardContinuationCases.frame

    def request(self, frame, tokens=(1, 3)):
        with frame.activate():
            window = torch.tensor([tokens], dtype=torch.long)
            activity = G.invocation_activity(self.decoder)
            activity.prepare(window, generated_length=len(tokens))
            return R.NativeForwardRequest(self.decoder, window, None, None, use_cache=True)

    def take(self, request):
        result = request.take()
        self.caches.append(result[1])
        return result

    @torch.no_grad()
    def test_real_native_boundary_defers_only_head_and_finishes_original_shape(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(), patch.object(self.decoder.language_head, "forward",
                        side_effect=AssertionError("head must not run during body staging")):
                    # A patched head is itself an unknown effect and is
                    # intentionally rejected before issuing a deferred row.
                    request.run(lambda: False)
                with self.assertRaisesRegex(ValueError, "effect owner"):
                    request.take()
            finally: request.close(); capture.close()

        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(): request.run(lambda: False)
                row, cache, state = self.take(request)
                self.assertIs(type(row), S.DeferredReadout)
                self.assertFalse(row.trial.committed)
                expected = self.decoder.language_head(row.normalized)[:, -1]
                with patch.object(F.N, "packed_forward_i8", wraps=F.N.packed_forward_i8) as calls:
                    # The finished carrier calls the unchanged real head.
                    actual = row.finish()
                self.assertGreater(calls.call_count, 0)
                self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
                self.assertEqual(tuple(actual.shape), (1, 8))
                self.assertFalse(state._standard_regional_trial.committed)
                G.commit_generation_result(state)
                with self.assertRaises(ValueError): row.finish()
            finally: request.close(); capture.close()

    @torch.no_grad()
    def test_foreign_frame_mutated_row_and_unknown_effects_decline(self):
        frame, foreign = self.frame(), self.frame()
        request = self.request(frame)
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(): request.run(lambda: False)
                row, _cache, _state = self.take(request)
                with foreign.activate():
                    with self.assertRaisesRegex(ValueError, "owner"): row.finish()
                row.normalized.add_(1)
                with self.assertRaisesRegex(ValueError, "native row"): row.finish()
            finally: request.close(); capture.close()

        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            hook = self.decoder.experts[0].register_forward_hook(lambda *_: None)
            try:
                with self.assertRaisesRegex(ValueError, "unknown native effects"):
                    S.StandardReadoutCapture(request)
            finally: hook.remove(); request.close()

    @torch.no_grad()
    def test_actual_normalized_native_view_keeps_lease_after_carrier_close(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(): request.run(lambda: False)
                row, _cache, _state = self.take(request)
                view = row.require_current()[:, :, :1]
                promise = capture.promise
                row.close(); capture.close()
                H.retry_generation_history_cleanup()
                self.assertIsNotNone(promise.lease)
                self.assertTrue(promise.storages)
                del view
                H.retry_generation_history_cleanup()
                self.assertIsNone(promise.lease)
            finally: request.close(); capture.close()

    @torch.no_grad()
    def test_retained_exception_and_lost_release_ack_remain_charged(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(): request.run(lambda: False)
                row, _cache, _state = self.take(request)
                promise = capture.promise
                def fail(value): raise RuntimeError(value[:, :, :1])
                failure = None
                try: fail(row.require_current())
                except RuntimeError as error: failure = error
                row.close(); capture.close()
                H.retry_generation_history_cleanup()
                self.assertIsNotNone(promise.lease)
                self.ledger.release_fault = True
                failure.__traceback__ = None
                failure.args = ()
                failure = None
                with self.assertRaises(H.GenerationHistoryCustodyError):
                    H.retry_generation_history_cleanup()
                self.assertIsNotNone(promise.lease)
                self.ledger.release_fault = False
                H.retry_generation_history_cleanup()
                self.assertIsNone(promise.lease)
            finally:
                self.ledger.release_fault = False
                request.close(); capture.close()

    @torch.no_grad()
    def test_capture_keeps_its_original_row_until_its_own_release_acknowledges(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(): request.run(lambda: False)
                row, _cache, _state = self.take(request)
                promise, denied = capture.promise, F.Pressure("original capture release refused")
                release = promise.lease.release
                calls = []

                def acknowledge():
                    calls.append(promise.lease)
                    if len(calls) == 1:
                        raise denied
                    return release()

                with patch.object(promise.lease, "release", side_effect=acknowledge):
                    with self.assertRaises(H.GenerationHistoryCustodyError) as refused:
                        capture.close()
                    self.assertIs(refused.exception.operation_error, denied)
                    self.assertIs(refused.exception.retirement_owner, promise)
                    self.assertIs(capture.row, row)
                    self.assertIs(capture.promise, promise)
                    self.assertFalse(capture.closed or row.closed)
                    capture.close()
                self.assertIs(calls[0], calls[1])
                self.assertEqual(len(calls), 2)
                self.assertIsNone(promise.lease)
                self.assertIsNone(capture.row)
                self.assertTrue(capture.closed and row.closed)
            finally:
                request.close(); capture.close()

    @torch.no_grad()
    def test_finished_head_reenters_original_private_readonly_observation_scope(self):
        import sys
        auto = importlib.import_module(F.PACKAGE + ".operation_auto_registry")
        diagnostic = importlib.import_module(F.PACKAGE + ".parameter_diagnostics")
        paging = importlib.import_module(F.PACKAGE + ".native_core_paging")
        frame = self.frame(); request = self.request(frame)
        probe = lambda: False
        with frame.activate():
            capture = S.StandardReadoutCapture(request)
            try:
                with capture.activate(): request.run(probe)
                row, _cache, _state = self.take(request)
                self.assertIs(capture.stopped, probe)
                prior = (auto.PRIVATE_OPERATION.get(), diagnostic._OBSERVERS.get(), paging._ACTIVITY_OBSERVATION.get())
                calls = []
                def profile(current, event, _argument):
                    if event == "call" and current.f_code is F.N.packed_forward_i8.__code__:
                        calls.append((auto.PRIVATE_OPERATION.get(), bool(diagnostic._OBSERVERS.get()),
                            paging._ACTIVITY_OBSERVATION.get(), I.current_generation_invocation() is frame))
                original_profile = sys.getprofile()
                try:
                    sys.setprofile(profile)
                    row.finish()
                finally: sys.setprofile(original_profile)
                self.assertTrue(calls)
                self.assertEqual(set(calls), {(True, True, False, True)})
                self.assertEqual((auto.PRIVATE_OPERATION.get(), diagnostic._OBSERVERS.get(), paging._ACTIVITY_OBSERVATION.get()), prior)
            finally: request.close(); capture.close()


class PreparedStandardReadoutCases(unittest.TestCase):
    module = PendingStandardContinuationCases.module
    decoder_shell = PendingStandardContinuationCases.decoder_shell
    close = PendingStandardContinuationCases.close
    close_sources = PendingStandardContinuationCases.close_sources
    frame = PendingStandardContinuationCases.frame

    def setUp(self):
        PendingStandardContinuationCases.setUp(self)
        self.captures = []
        self.addCleanup(self.close_captures)
        with F.N.native_packed_initialization(torch.Generator().manual_seed(23)):
            self.decoder.language_head = F.N.PackedAdaptiveBitLinear(2, 133, bias=True)
        self.decoder.language_head.add_parallel_connection_(67, 1, sign=-1)
        self.decoder.language_head.eval()

    def close_captures(self):
        for capture in reversed(self.captures): capture.close()

    @torch.no_grad()
    def rows(self, count=3):
        frames, rows, tokens = [self.frame()], [], [1, 3]
        for index in range(count):
            frame = frames[-1]
            with frame.activate():
                activity = G.invocation_activity(self.decoder)
                window = torch.tensor([tokens], dtype=torch.long)
                activity.prepare(window, generated_length=len(tokens))
                request = R.NativeForwardRequest(self.decoder, window, None, None, use_cache=True)
                capture = S.StandardReadoutCapture(request); self.captures.append(capture)
                with capture.activate(): request.run(lambda: False)
                row, cache, _state = request.take(); self.caches.append(cache)
                request.close()
                rows.append(row)
                if index + 1 < count:
                    successor = activity.fork_pending(activity.pending)
                    names = {name: {} for name, module in self.decoder.named_modules()
                        if isinstance(module, I.GenerationMetadataOwner)}
                    child = self.frame(restored=names)
                    child.state_for(self.decoder)[G.ACTIVITY_FIELD] = successor
                    frames.append(child)
            tokens.append(4 + index)
        return frames, rows

    @torch.no_grad()
    def test_only_integer_tiles_batched_original_quantizer_epilogue_bias_contacts_preserved(self):
        frames, rows = self.rows()
        expected = []
        for frame, row in zip(frames, rows):
            with frame.activate(): expected.append(self.decoder.language_head(row.normalized)[:, -1])
        prepared = P.PreparedStandardReadouts(rows)
        try:
            self.assertEqual(len(prepared.tiles), 3)
            self.assertEqual(tuple(prepared.quantized.shape), (3, 2))
            for index, (frame, row) in enumerate(zip(frames, rows)):
                with frame.activate(), prepared.activate(index): actual = row.finish()
                self.assertTrue(torch.equal(actual.view(torch.uint8), expected[index].view(torch.uint8)))
                self.assertFalse(row.trial.committed)
            # Per-row parallel contacts must never mutate the shared batch.
            for tile in prepared.tiles:
                self.assertEqual(tile.dtype, torch.int64)
        finally: prepared.close()

    @torch.no_grad()
    def test_changed_actual_head_source_rejects_prepared_tile(self):
        frames, rows = self.rows(2)
        prepared = P.PreparedStandardReadouts(rows)
        try:
            self.decoder.language_head.fill_ternary_(-1)
            with frames[0].activate():
                with self.assertRaisesRegex(ValueError, "owner"):
                    with prepared.activate(0): rows[0].finish()
        finally: prepared.close()

    @torch.no_grad()
    def test_native_quantized_and_dot_views_retain_real_batch_custody(self):
        _frames, rows = self.rows(2)
        prepared = P.PreparedStandardReadouts(rows)
        promise = prepared.promise
        quantized_view = prepared.quantized[:, :1]
        dot_view = prepared.tiles[0][:1, :1]
        prepared.close()
        H.retry_generation_history_cleanup()
        self.assertIsNotNone(promise.lease)
        del quantized_view
        H.retry_generation_history_cleanup()
        self.assertIsNotNone(promise.lease)
        del dot_view
        H.retry_generation_history_cleanup()
        self.assertIsNone(promise.lease)

    @torch.no_grad()
    def test_failed_batch_exception_keeps_real_quantized_storage_promise(self):
        _frames, rows = self.rows(2)
        before = set(self.ledger.held)
        failure = None
        with patch.object(torch, "cat", side_effect=MemoryError("injected staged batch assembly failure")):
            try: P.PreparedStandardReadouts(rows)
            except MemoryError as error: failure = error
        self.assertIsNotNone(failure)
        H.retry_generation_history_cleanup()
        self.assertTrue(set(self.ledger.held) - before)
        failure.__traceback__ = None
        failure = None
        F.gc.collect()
        H.retry_generation_history_cleanup()
        self.assertEqual(set(self.ledger.held), before)

    @torch.no_grad()
    def test_first_row_stop_survives_failed_prepared_readout_release(self):
        _frames, rows = self.rows(2)
        before = set(self.ledger.held)
        stopped = InterruptedError("original staged quantization Stop")
        refused = OSError("original readout RAM release refused")
        releases = []

        def refuse():
            releases.append(refused)
            raise refused

        self.ledger.on_release = refuse
        try:
            with patch.object(F.N, "_quantize_activation_int8", side_effect=stopped):
                with self.assertRaises(InterruptedError) as raised:
                    P.PreparedStandardReadouts(rows)
            self.assertIs(raised.exception, stopped)
            self.assertIs(stopped.readout_cleanup_error.operation_error.__cause__, refused)
            self.assertEqual(releases, [refused])
            self.assertEqual(len(set(self.ledger.held) - before), 1)
        finally:
            self.ledger.on_release = None
            H.retry_generation_history_cleanup()
        stopped.readout_retirement_owner.close()
        self.assertEqual(set(self.ledger.held), before)

    @torch.no_grad()
    def test_actual_cold_head_pager_pin_survives_every_original_row_head(self):
        import tempfile
        from pathlib import Path
        paging = importlib.import_module(F.PACKAGE + ".native_core_paging")
        with tempfile.TemporaryDirectory(prefix="omni-staged-cold-head-") as directory:
            pager = paging.NativeCorePager(Path(directory), cpu_hot_bytes=0)
            try:
                with pager.construction(), F.N.native_packed_initialization(torch.Generator().manual_seed(33)):
                    self.decoder.language_head = F.N.PackedAdaptiveBitLinear(2, 133, bias=True)
                self.decoder.eval()
                head = self.decoder.language_head
                owner = pager._owners[head]
                frames, rows = self.rows(2)
                self.assertEqual(owner.pins, 0)
                prepared = P.PreparedStandardReadouts(rows)
                try:
                    self.assertEqual(owner.pins, 1)
                    for index, (frame, row) in enumerate(zip(frames, rows)):
                        with frame.activate():
                            expected = head(row.normalized)[:, -1]
                            with prepared.activate(index): actual = row.finish()
                            self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
                            self.assertEqual(owner.pins, 1)
                finally: prepared.close()
                self.assertEqual(owner.pins, 0)
            finally: pager.close()

    @torch.no_grad()
    def test_actual_pager_stop_still_retires_independent_readout_promise(self):
        from pathlib import Path
        import tempfile

        paging = importlib.import_module(F.PACKAGE + ".native_core_paging")
        with tempfile.TemporaryDirectory(prefix="omni-staged-head-stop-") as directory:
            pager = paging.NativeCorePager(Path(directory), cpu_hot_bytes=0)
            try:
                with pager.construction(), F.N.native_packed_initialization(torch.Generator().manual_seed(37)):
                    self.decoder.language_head = F.N.PackedAdaptiveBitLinear(2, 133, bias=True)
                self.decoder.eval()
                _frames, rows = self.rows(2)
                before = set(self.ledger.held)
                prepared = P.PreparedStandardReadouts(rows)
                resident = pager._owners[self.decoder.language_head]
                stop = InterruptedError("original pager cooling Stop")
                try:
                    self.assertEqual(resident.pins, 1)
                    with patch.object(pager, "cool_to_budget", side_effect=stop):
                        with self.assertRaises(InterruptedError) as raised:
                            prepared.close()
                    self.assertIs(raised.exception, stop)
                    self.assertEqual(resident.pins, 0)
                    H.retry_generation_history_cleanup()
                    self.assertEqual(set(self.ledger.held), before)
                finally:
                    prepared.close()
            finally:
                pager.close()


class DerivedContactSortCases(unittest.TestCase):
    module = PendingStandardContinuationCases.module
    decoder_shell = PendingStandardContinuationCases.decoder_shell
    close = PendingStandardContinuationCases.close
    close_sources = PendingStandardContinuationCases.close_sources

    def setUp(self):
        PendingStandardContinuationCases.setUp(self)
        head = self.decoder.language_head
        head.add_parallel_connection_(0, 1, sign=-1)
        head.add_parallel_connection_(0, 0, sign=1)
        self.decoder.eval()
        self.page = next(iter(head.parallel_connections.pages.values()))

    @torch.no_grad()
    def test_first_ordinary_head_build_and_corrupt_rematerialized_cache_leave_source_exact(self):
        head, page = self.decoder.language_head, self.page
        value = torch.tensor([[[.2, -.7]]])
        signature = self.decoder._generation_signature(None)
        version = int(page._sort_order._version)
        expected = head(value)
        self.assertGreater(int(page._sort_order._version), version)
        self.assertEqual(self.decoder._generation_signature(None), signature)
        self.assertTrue(C.canonical_contact_sort_cache(page, "_sort_order"))
        for replace in (False, True):
            if replace: page._buffers["_sort_order"] = torch.full_like(page._sort_order, 255)
            else: page._sort_order.fill_(255)
            page._order_live = 1024
            actual = head(value)
            self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
            self.assertEqual(page._order_live, 2)
            self.assertEqual(self.decoder._generation_signature(None), signature)

    @torch.no_grad()
    def test_learned_contact_bytes_always_invalidate_original_source(self):
        for field in ("_record_meta", "_packed_sign", "_connection_state"):
            value = getattr(self.page, field)
            before = self.decoder._generation_signature(None)
            value.reshape(-1)[0].bitwise_xor_(1)
            self.assertNotEqual(self.decoder._generation_signature(None), before)

    @torch.no_grad()
    def test_unknown_instance_class_and_code_overrides_keep_ordinary_sort_binding(self):
        page = self.page
        original = C.PackedContactPage.ordered_slots
        for scope in (patch.object(page, "ordered_slots", original.__get__(page)),
                patch.object(C.PackedContactPage, "ordered_slots", lambda self: 0)):
            with scope:
                self.assertFalse(C.canonical_contact_sort_cache(page, "_sort_order"))
                before = self.decoder._generation_signature(None)
                page._sort_order.zero_()
                self.assertNotEqual(self.decoder._generation_signature(None), before)
        before_code = original.__code__
        try:
            original.__code__ = (lambda self: 0).__code__
            self.assertFalse(C.canonical_contact_sort_cache(page, "_sort_order"))
        finally: original.__code__ = before_code
        class CustomPage(C.PackedContactPage): pass
        self.assertFalse(C.canonical_contact_sort_cache(CustomPage(), "_sort_order"))

    @torch.no_grad()
    def test_effectful_torch_modes_and_subclasses_keep_literal_legacy_cache_operation_trace(self):
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode

        # Literal former id/version-only implementations are the reference,
        # not the new helper with its mode guard disabled.
        def legacy_header(page):
            signature = (id(page._record_meta), int(page._record_meta._version))
            if signature != page._header_version:
                flags = page._record_meta[:, 1]
                if bool((flags > 2).any()): raise ValueError("invalid presence flag")
                occupied = torch.nonzero(flags, as_tuple=False).flatten()
                page._used = int(occupied[-1]) + 1 if occupied.numel() else 0
                if page._used and not bool(flags[:page._used].ne(0).all()): raise ValueError("noncontiguous slots")
                page._live = int(flags.eq(1).sum())
                page._header_version = signature
            return page._used, page._live

        def legacy_ordered(page):
            signature = (id(page._record_meta), int(page._record_meta._version))
            if signature != page._order_version:
                records = [(record[0], record[1], slot) for slot in range(legacy_header(page)[0])
                    if (record := page._record(slot)) is not None]
                records.sort()
                order = torch.tensor([slot for _row, _column, slot in records], dtype=torch.int32)
                page._sort_order.zero_()
                page._sort_order[:len(records), 0].copy_((order & 255).to(torch.uint8))
                page._sort_order[:len(records), 1].copy_((order >> 8).to(torch.uint8))
                page._order_live = len(records)
                page._order_version = signature
            return page._order_live

        def make_page():
            page = C.PackedContactPage()
            page.write(0, 1, 7, 0x56, 0)
            page.write(1, 0, 2, 0x54, 0)
            return page

        class EffectfulMetadataMode(TorchFunctionMode):
            def __init__(self): self.calls = []
            def __torch_function__(self, function, types, args=(), kwargs=None):
                name = getattr(function, "__name__", str(function))
                self.calls.append((name, getattr(getattr(function, "__self__", None), "__name__", None)))
                if name in {"stride", "storage_offset", "untyped_storage", "is_contiguous", "is_conj", "is_neg"}:
                    raise RuntimeError("effectful extra metadata query: " + name)
                return function(*args, **({} if kwargs is None else kwargs))

        class TraceDispatch(TorchDispatchMode):
            def __init__(self): self.calls = []
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                self.calls.append(str(function))
                return function(*args, **({} if kwargs is None else kwargs))

        for mode_type in (EffectfulMetadataMode, TraceDispatch):
            for warm in (False, True):
                reference, actual = make_page(), make_page()
                if warm:
                    legacy_header(reference); legacy_ordered(reference)
                    actual.header(); actual.ordered_slots()
                else:
                    reference._header_version = reference._order_version = None
                    actual._header_version = actual._order_version = None
                expected_mode, actual_mode = mode_type(), mode_type()
                with expected_mode: expected = legacy_header(reference), legacy_ordered(reference)
                with actual_mode:
                    observed = actual.header(), actual.ordered_slots()
                    self.assertFalse(C.canonical_contact_sort_cache(actual, "_sort_order"))
                self.assertEqual(observed, expected)
                self.assertEqual(actual_mode.calls, expected_mode.calls, (mode_type.__name__, warm))
                self.assertTrue(torch.equal(actual._sort_order, reference._sort_order))
                self.assertIsNone(actual._order_native_binding)

        # Positive control: this real mode would reject the extra stride
        # query, rather than being an inert logging stub.
        with EffectfulMetadataMode(), self.assertRaisesRegex(RuntimeError, "extra metadata"):
            torch.zeros(1).stride()

        class EffectfulTensor(torch.Tensor):
            def stride(self, *args): raise RuntimeError("subclass stride side effect")
            def untyped_storage(self): raise RuntimeError("subclass storage side effect")
            def is_contiguous(self, *args, **kwargs): raise RuntimeError("subclass layout side effect")
        for field in ("_record_meta", "_sort_order"):
            page = make_page()
            page._buffers[field] = torch.Tensor._make_subclass(EffectfulTensor, page._buffers[field], False)
            expected = legacy_header(page), legacy_ordered(page)
            self.assertEqual((page.header(), page.ordered_slots()), expected)
            self.assertFalse(C.canonical_contact_sort_cache(page, "_sort_order"))

        with EffectfulMetadataMode():
            before = self.decoder._generation_signature(None)
            self.page._sort_order.zero_()
            self.assertNotEqual(self.decoder._generation_signature(None), before)


class GenuineStandardReadoutRoundCases(unittest.TestCase):
    module = PendingStandardContinuationCases.module
    decoder_shell = PendingStandardContinuationCases.decoder_shell
    close = PendingStandardContinuationCases.close
    close_sources = PendingStandardContinuationCases.close_sources
    frame = PendingStandardContinuationCases.frame

    def setUp(self):
        PendingStandardContinuationCases.setUp(self)
        self.rounds = []
        self.addCleanup(self.close_rounds)
        with F.N.native_packed_initialization(torch.Generator().manual_seed(91)):
            self.decoder.language_head = F.N.PackedAdaptiveBitLinear(2, 8, bias=True)
        with torch.no_grad():
            self.decoder.language_head.fill_ternary_(0)
            bias = torch.zeros((1, 8), dtype=torch.int8); bias[0, 7] = 1
            self.decoder.language_head._packed_forward_bias.copy_(F.N.pack_ternary_weight(bias))
        self.decoder.eval()

    def close_rounds(self):
        for round in self.rounds: round.close()
        self.rounds.clear()

    def request(self, frame, tokens=(1, 3), cache=None, *, cue=None):
        with frame.activate():
            window = torch.tensor([tokens], dtype=torch.long)
            activity = G.invocation_activity(self.decoder)
            activity.prepare(window, generated_length=len(tokens), cue=cue)
            return R.NativeForwardRequest(self.decoder, window, cue, cache, use_cache=True)

    def setup_lookup_head(self, *, preferred=7):
        with F.N.native_packed_initialization(torch.Generator().manual_seed(91)):
            self.decoder.language_head = F.N.PackedAdaptiveBitLinear(2, 261, bias=True)
        self.decoder.language_head.fill_ternary_(0)
        bias = torch.zeros((1, 261), dtype=torch.int8); bias[0, preferred] = 1
        self.decoder.language_head._packed_forward_bias.copy_(F.N.pack_ternary_weight(bias))
        self.decoder.eval()

    @torch.no_grad()
    def test_private_auto_pricing_compares_original_sampler_and_installs_only_wins(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        self.setup_lookup_head()
        pricing = importlib.import_module(F.PACKAGE + ".standard_staged_pricing")
        binding = importlib.import_module(F.PACKAGE + ".cached_whole_operation_auto")
        auto_module = importlib.import_module(F.PACKAGE + ".operation_auto_policy")
        wire = importlib.import_module(F.PACKAGE + ".utf8_text_boundary")
        flags_module = importlib.import_module(F.PACKAGE + ".reply_execution_planner")
        scheduler = importlib.import_module(F.PACKAGE + ".whole_path_scheduler")
        ops = SimpleNamespace(pure_scope=lambda _stopped: nullcontext(),
            _hash_tensor=self.fingerprint, cache_sha=self.cache_bytes)
        auto = auto_module.OperationAutoPolicy("fixture", SimpleNamespace(cached_operations=ops))
        auto._review, auto._phase = {}, "awaiting-operation"
        binding.bind_cached_whole_operation(self.decoder, auto)
        brain = SimpleNamespace(decoder=self.decoder, brain_id="fixture")
        path = SimpleNamespace(closed=False, operation="chat", request_id="fixture-request",
            scheduler=SimpleNamespace(ops=SimpleNamespace(brain=brain)))
        owner = scheduler._CURRENT.set(path)
        self.addCleanup(scheduler._CURRENT.reset, owner)
        session = SimpleNamespace(brain_id="fixture", stream_id="turn",
            requested=threading.Event(), suspension_requested=threading.Event(), self_wait_requested=threading.Event())
        key = ("fixture", "turn")
        flags = flags_module.bind_reply_controls(brain, path.request_id, "turn",
            sessions={key: session}, key=key, session=session, cancellation=threading.Event())
        self.assertIs(type(flags), flags_module.ReplyControlFlags)
        self.addCleanup(flags_module.retire_reply_controls, brain, flags)
        frame, losing_frame = self.frame(), self.frame()
        generator = torch.Generator().manual_seed(17)
        original_rng = generator.get_state()
        history = (1, 7, 7, 7, 7)
        with frame.activate():
            boundary = wire.Utf8TextBoundary()
            sampling = dict(temperature=.9, top_k=1, noise=.01, text_boundaries=[boundary], remaining_tokens=3)
            for winner in (True, False):
                with self.subTest(winner=winner), (frame if winner else losing_frame).activate() as current_frame:
                    activity = G.invocation_activity(self.decoder)
                    request = self.request(current_frame, history)
                    source = activity.source
                    try:
                        attempts = []
                        execute = pricing._Trial.execute

                        def trace(trial, *args, **kwargs):
                            try:
                                result = execute(trial, *args, **kwargs)
                            except BaseException as error:
                                keep = getattr(trial.round, "_next_keep", None)
                                failure = getattr(keep, "failure", None)
                                trace_at = None if failure is None else failure.__traceback__
                                details = ()
                                while trace_at is not None:
                                    if "graph" in trace_at.tb_frame.f_locals:
                                        details += (trace_at.tb_frame.f_code.co_name, trace_at.tb_frame.f_locals["graph"] is None)
                                    trace_at = trace_at.tb_next
                                attempts.append((kwargs["asynchronous"], str(error), failure, details))
                                raise
                            attempts.append((kwargs["asynchronous"], result[0]))
                            return result

                        elapsed = (200, 100 if winner else 300, 200) * (2 if winner else 1)
                        elapsed += (200, 60 if winner else 300, 200) * (2 if winner else 1)
                        counts = iter(value for at, duration in enumerate(elapsed) for value in (1000 * at, 1000 * at + duration))
                        with patch.object(pricing, "_proposals", wraps=pricing._proposals) as propose, \
                                patch.object(pricing._Trial, "execute", new=trace), \
                                patch.object(pricing, "time", SimpleNamespace(perf_counter_ns=lambda: next(counts))):
                            measured = pricing.maybe_price_standard_lookup(request, generator, sampling=sampling,
                                live_sampling=(.9, 1, .01, 17, True), remaining_tokens=3, stop_event=flags)
                            propose.assert_called_once()
                        self.assertEqual(measured is not None, winner)
                        self.assertIs(vars(self.decoder).get(W._MEASURED_LOOKUP), measured)
                        self.assertIs(activity.source, source)
                        self.assertIsNone(activity.history._root)
                        self.assertEqual((boundary.remaining, boundary.ended), (0, False))
                        self.assertTrue(torch.equal(generator.get_state(), original_rng))
                        if winner:
                            self.assertTrue(measured._async_one, attempts)
                            plan = vars(request)[W._SHARED_LOOKUP]
                            stop = threading.Event()
                            options = dict(depth=2, pricing=measured, stop_after_eos=True,
                                text_boundary=boundary, remaining_tokens=3, stop_event=stop)
                            lookup = importlib.import_module(F.PACKAGE + ".native_draft_lookup")
                            with patch.object(lookup, "lookup_competitors", side_effect=AssertionError("shared live offer rebuilt")):
                                sibling = R.NativeForwardRequest(self.decoder, request.window, request.cue, None, use_cache=True)
                                try: self.assertIsNone(W.StandardReadoutRound.from_lookup(sibling, **options))
                                finally: sibling.close()
                                stop.set()
                                with self.assertRaises(InterruptedError): W.StandardReadoutRound.from_lookup(request, **options)
                                self.assertIsNotNone(plan.promise)
                                stop.clear()
                                round_ = W.StandardReadoutRound.from_lookup(request, **options)
                            self.rounds.append(round_)
                            self.assertIsNone(plan.promise)  # Actual first forward retired proposal bytes.
                            self.assertIs(vars(self.decoder).get(W._MEASURED_LOOKUP), measured)
                            logits, cache, state = round_.deliver_to_generation(request.window, cue=request.cue, retained_cache=None)
                            self.caches.append(cache)
                            G.commit_generation_result(state)
                            round_.start_next_keep()
                            token = int(self.sample(logits, generator)[0].item())
                            self.assertTrue(round_.generation_accepts_next(token))
                            tail = round_.deliver_to_generation(torch.tensor([history + (token,)]), cue=request.cue, retained_cache=cache)
                            self.assertIsNotNone(tail)
                            self.caches.append(tail[1])
                            G.commit_generation_result(tail[2])
                            round_.retire_replaced_cache(cache)
                            round_.close()
                            self.assertNotIn(W._MEASURED_LOOKUP, vars(self.decoder))
                            generator.set_state(original_rng)
                        auto._authority_revision += 1
                    finally:
                        request.close()

    @torch.no_grad()
    def test_rejected_capture_retires_paid_private_inputs_without_cyclic_collection(self):
        for refuse in (False, True):
            with self.subTest(refuse=refuse):
                baseline = dict(self.ledger.held)
                frame, stop_event = self.frame(), threading.Event()
                enabled = gc.isenabled()
                gc.disable()
                try:
                    with frame.activate():
                        request = self.request(frame)
                        round_ = W.StandardReadoutRound(request, (7, 7), stop_event.is_set)
                        self.rounds.append(round_)
                        captures = tuple(weakref.ref(stage.capture) for stage in round_.stages)
                        windows = tuple(weakref.ref(stage.request.window) for stage in round_.stages[1:])
                        if refuse:
                            fork = round_.stages[-1].cache_fork
                            lease = fork.leases[-1]
                            original = lease.release
                            stop = InterruptedError("original staged retirement Stop")
                            attempts = []

                            def release():
                                attempts.append(lease)
                                if len(attempts) == 1:
                                    raise stop
                                return original()

                            with patch.object(lease, "release", side_effect=release):
                                with self.assertRaises(InterruptedError) as rejected:
                                    round_.close()
                                self.assertIs(rejected.exception, stop)
                                self.assertIs(round_.stages[-1].cache_fork, fork)
                                self.assertIs(fork.leases[-1], lease)
                                self.assertIs(round_.stages[-1].capture, captures[-1]())
                                self.assertIsNotNone(windows[-1]())
                                stop.__traceback__ = None
                                round_.close()
                            self.assertEqual(attempts, [lease, lease])
                        else:
                            round_.close()
                        self.assertTrue(round_.closed)
                        self.assertEqual(round_.next, 0)
                        self.assertEqual(round_.stages, [])
                    frame.close_ultra_activity()
                    request = None
                    H.retry_generation_history_cleanup()
                    self.assertTrue(all(ref() is None for ref in (*captures, *windows)))
                    self.assertEqual(self.ledger.held, baseline)
                finally:
                    if enabled:
                        gc.enable()

    @torch.no_grad()
    def test_current_lookup_commits_only_actual_prefix_and_matches_serial_after_correction(self):
        self._assert_lookup_commits_only_actual_prefix((1, 3, 7, 6, 4, 1, 3))

    @torch.no_grad()
    def test_lookup_keeps_the_original_learned_cue_across_acceptance_and_correction(self):
        self._assert_lookup_commits_only_actual_prefix((1, 3, 7, 6, 4, 1, 3),
            cue=torch.tensor([0.25, -0.5], dtype=torch.float32))

    @torch.no_grad()
    def test_cached_lookup_forks_the_committed_cache_without_mutating_it(self):
        self._assert_lookup_commits_only_actual_prefix((1, 3, 7, 6, 4, 1, 3),
            cue=torch.tensor([0.25, -0.5], dtype=torch.float32), use_retained_cache=True)

    @torch.no_grad()
    def test_live_generation_commits_only_accepted_staged_tail_under_measured_gate(self):
        self.setup_lookup_head()
        history = (6, 1, 3, 7, 7, 4, 1, 3)
        prompt = torch.tensor([history], dtype=torch.long)
        cue = torch.tensor([0.25, -0.5], dtype=torch.float32)
        options = dict(memory_bias=cue, max_new_tokens=4, seed=17, top_k=1, noise=.01,
                       allow_cached_execution=True)
        plain, entropy = self.decoder.generate(prompt, **options)
        frame = self.frame()
        with frame.activate():
            previous = self.request(frame, history, cue=cue)
            previous.run(lambda: False)
            _, cache, state = previous.take()
            previous.close()
            self.caches.append(cache)
            G.commit_generation_result(state)
            request = self.request(frame, (*history, 7), cache, cue=cue)
            price = W.StandardLookupPricing(request, live_sampling=(.9, 1, .01, 17, True))
            for _ in range(2):
                self.assertTrue(price.record_verified(request, depth=2, accepted=2,
                    plain_before_ns=300, staged_ns=100, plain_after_ns=300))
            request.close()

        handed, rounds = [], []
        deliver = W.StandardReadoutRound.deliver_to_generation

        def capture(round_, window, **kwargs):
            value = deliver(round_, window, **kwargs)
            if value is not None:
                handed.append((round_.next, kwargs["retained_cache"] is not None))
                if not rounds: rounds.append((round_, len(round_.stages)))
            return value

        with patch.object(W.StandardReadoutRound, "deliver_to_generation", new=capture):
            actual, entropy_staged = self.decoder.generate(prompt, **options)
        self.assertTrue(torch.equal(actual, plain))
        self.assertEqual(entropy_staged, entropy)
        self.assertEqual(handed, [(1, True), (2, True)])
        self.assertEqual(len(rounds), 1)
        round_, built = rounds[0]
        self.assertEqual((built, round_.next, round_.closed), (3, 2, True))

        with patch.object(W.StandardReadoutRound, "from_lookup",
                          side_effect=AssertionError("unqualified control attempted private work")):
            fallback, entropy_fallback = self.decoder.generate(prompt, **options,
                cached_cancelled=lambda: self.fail("world callback run from Standard staged path"))
        self.assertTrue(torch.equal(fallback, plain))
        self.assertEqual(entropy_fallback, entropy)

    @torch.no_grad()
    def test_live_measured_tree_shares_rows_and_corrects_from_its_actual_retained_child(self):
        self.setup_lookup_head()
        self.decoder.config.max_seq_len = 32
        # Longest copy offers 7,6; the current four-gram vote offers 7,7.
        # Row 7 is shared; the target picks the second branch.
        history = (6, 1, 3, 4, 7, 7, 6, 4, 1, 3, 4, 7, 7, 7, 6, 1, 3, 4)
        prompt = torch.tensor([history], dtype=torch.long)
        cue = torch.tensor([0.25, -0.5], dtype=torch.float32)
        options = dict(memory_bias=cue, max_new_tokens=5, seed=17, top_k=1, noise=.01,
                       allow_cached_execution=True)
        plain, entropy = self.decoder.generate(prompt, **options)
        frame = self.frame()
        shape = (-1, 0, 0)
        with frame.activate():
            previous = self.request(frame, history, cue=cue)
            previous.run(lambda: False)
            _, cache, state = previous.take()
            previous.close()
            self.caches.append(cache)
            G.commit_generation_result(state)
            request = self.request(frame, (*history, 7), cache, cue=cue)
            price = W.StandardLookupPricing(request, live_sampling=(.9, 1, .01, 17, True))
            for _ in range(2):
                price.record_verified(request, depth=2, accepted=2,
                    plain_before_ns=300, staged_ns=150, plain_after_ns=300)
            self.assertEqual(price._select_verifier(request, 2), ("chain", 2, None))
            self.assertIsNone(price._select_verifier(request, 2, "tree"))
            for _ in range(2):
                price.record_verified(request, depth=2, accepted=2, verifier="tree", verifier_shape=shape,
                    plain_before_ns=300, staged_ns=75, plain_after_ns=300)
            self.assertEqual(price._select_verifier(request, 2), ("tree", 2, shape))
            request.close()

        chosen, rounds = [], []
        deliver = W.StandardReadoutRound.deliver_to_generation

        def capture(round_, window, **kwargs):
            value = deliver(round_, window, **kwargs)
            if value is not None:
                chosen.append(round_._accepted_stage)
                if not rounds: rounds.append((round_, tuple(stage.row.trial for stage in round_.stages)))
            return value

        with patch.object(W.StandardReadoutRound, "deliver_to_generation", new=capture):
            actual, entropy_staged = self.decoder.generate(prompt, **options)
        self.assertTrue(torch.equal(actual, plain))
        self.assertEqual(entropy_staged, entropy)
        self.assertEqual(chosen, [0, 1, 3])
        round_, trials = rounds[0]
        self.assertEqual((round_.verifier_shape, round_.closed), (shape, True))
        self.assertEqual([trial.committed for trial in trials], [True, True, False, True])
        self.assertTrue(all(trial.closed for trial in trials))

    @torch.no_grad()
    def test_live_one_step_keep_overlaps_sampling_and_fences_accept_or_correction(self):
        self.setup_lookup_head()
        accepted = (6, 1, 3, 7, 7, 4, 1, 3)
        rejected = (6, 1, 3, 7, 6, 4, 1, 3)
        cue = torch.tensor([0.25, -0.5], dtype=torch.float32)
        options = dict(memory_bias=cue, max_new_tokens=4, seed=17, top_k=1, noise=.01,
                       allow_cached_execution=True)
        expected = [self.decoder.generate(torch.tensor([history]), **options) for history in (accepted, rejected)]
        frame = self.frame()
        with frame.activate():
            previous = self.request(frame, accepted, cue=cue)
            previous.run(lambda: False)
            _, cache, state = previous.take()
            previous.close()
            self.caches.append(cache)
            G.commit_generation_result(state)
            request = self.request(frame, (*accepted, 7), cache, cue=cue)
            price = W.StandardLookupPricing(request, live_sampling=(.9, 1, .01, 17, True), asynchronous=True)
            self.assertFalse(price.record_verified(request, depth=1, accepted=1,
                plain_before_ns=250, staged_ns=70, plain_after_ns=250))
            for _ in range(2):
                price.record_verified(request, depth=1, accepted=1, asynchronous=True,
                    plain_before_ns=250, staged_ns=70, plain_after_ns=250)
            request.close()

        for index, history in enumerate((accepted, rejected)):
            with self.subTest(accepted=index == 0):
                entered, sampled = threading.Event(), threading.Event()
                kept, inspected, accepted_picks = [], [], []
                owner_thread = threading.get_ident()
                start, run = W._NextCacheKeep.start, W._NextCacheKeep._run
                decision = W.StandardReadoutRound.generation_accepts_next
                sample = F.N.sample_native_token

                def start_keep(job):
                    kept.append(job)
                    start(job)

                def paused_child(job):
                    inspected.append(threading.get_ident())
                    entered.set()
                    if sampled.wait(1):
                        run(job)

                def actual_sample(*args, **kwargs):
                    if kept and not sampled.is_set():
                        try:
                            self.assertTrue(entered.wait(1))
                            self.assertNotEqual(inspected[0], owner_thread)
                            self.assertIn(kept[0].stack_bytes, self.ledger.held.values())
                            self.assertIsNotNone(kept[0].stack)
                            self.assertFalse(kept[0].stage.delivered)
                            self.assertIsNone(kept[0].stage.logits)
                        finally:
                            sampled.set()
                    return sample(*args, **kwargs)

                def actual_pick(round_, pick):
                    value = decision(round_, pick)
                    accepted_picks.append((round_.next, pick, value, round_.stopped()))
                    return value

                with (patch.object(W._NextCacheKeep, "start", new=start_keep),
                      patch.object(W._NextCacheKeep, "_run", new=paused_child),
                      patch.object(W.StandardReadoutRound, "generation_accepts_next", new=actual_pick),
                      patch.object(F.N, "sample_native_token", new=actual_sample)):
                    actual, entropy = self.decoder.generate(torch.tensor([history]), **options)
                self.assertTrue(torch.equal(actual, expected[index][0]))
                self.assertEqual(entropy, expected[index][1])
                self.assertEqual(len(kept), 1)
                self.assertTrue(sampled.is_set())
                job = kept[0]
                self.assertFalse(job.thread.is_alive())
                self.assertIsNone(job.stack)
                self.assertTrue(job.owner.closed)
                self.assertEqual(job.stage.delivered, index == 0,
                                 (job.owner.proposal, job.failure, job.stage.request.closed, accepted_picks))

    @torch.no_grad()
    def test_long_lookup_with_a_proven_short_suffix_keeps_target_and_rng(self):
        self.decoder.config.max_seq_len = 64  # This fixture normally admits only 16 tokens.
        self._assert_lookup_commits_only_actual_prefix((4,) * 32 + (1, 3, 7, 6, 4, 1, 3),
            drafter_context_tokens=7)

    def _assert_lookup_commits_only_actual_prefix(self, history, *, drafter_context_tokens=None,
            cue=None, use_retained_cache=False):
        self.setup_lookup_head()

        def execute(lookup):
            frame = self.frame()
            tokens, records, cache = history, [], None
            generator = torch.Generator().manual_seed(17)
            pending = None
            with frame.activate():
                if use_retained_cache:
                    request = self.request(frame, tokens[:-1], cue=cue)
                    request.run(lambda: False)
                    _, cache, state = request.take()
                    request.close()
                    self.caches.append(cache)
                    G.commit_generation_result(state)
                retained = cache
                if lookup:
                    request = self.request(frame, tokens, retained, cue=cue)
                    retained_bytes = None if retained is None else self.cache_bytes(retained)
                    pending = W.StandardReadoutRound.from_lookup(request, depth=2,
                        stop_event=threading.Event(), drafter_context_tokens=drafter_context_tokens)
                    self.assertIs(pending.original.window, request.window)
                    self.assertEqual(request.window.shape[1], len(history))
                    self.assertEqual(pending.proposal, (7, 6))
                    self.rounds.append(pending)
                    rejected = pending.stages[-1].row.trial
                    if retained is not None:
                        self.assertEqual(self.cache_bytes(retained), retained_bytes)
                        self.assertIsNot(pending.stages[0].cache, retained)
                        self.assertFalse(request.done or request.closed)
                        with self.assertRaisesRegex(ValueError, "original retained cache"):
                            pending.deliver(request.window, cue=cue)
                        statistic = retained.hidden_sum.clone()
                        retained.hidden_sum.add_(1)
                        try:
                            with self.assertRaisesRegex(ValueError, "original retained cache"):
                                pending.deliver(request.window, cue=cue, retained_cache=retained)
                        finally:
                            retained.hidden_sum.copy_(statistic)
                    if cue is not None:
                        with self.assertRaisesRegex(ValueError, "original learned cue"):
                            pending.deliver(request.window, cue=cue.clone())
                for index in range(3):
                    if pending is not None:
                        logits, cache, state = pending.deliver(torch.tensor([tokens]), cue=cue,
                            retained_cache=retained if index == 0 else None)
                    else:
                        request = self.request(frame, tokens, cache, cue=cue)
                        request.run(lambda: False)
                        logits, cache, state = request.take()
                        request.close()
                    self.caches.append(cache)
                    if cue is not None: self.assertIsNotNone(cache.memory_hidden)
                    G.commit_generation_result(state)
                    draw = self.sample(logits, generator)
                    token = int(draw[0].item())
                    records.append((self.fingerprint(logits), draw[1:], token, self.fingerprint(generator.get_state()),
                        self.history(G.invocation_activity(self.decoder)), self.cache_bytes(cache)))
                    tokens += (token,)
                    if pending is not None and token != pending.proposal[index]:
                        self.assertEqual(index, 1)
                        pending.close()
                        self.assertTrue(rejected.closed)
                        self.assertFalse(rejected.committed)
                        pending = None
                self.assertEqual(tokens, history + (7, 7, 7))
            return records

        before = torch.get_rng_state().clone()
        self.assertEqual(execute(True), execute(False))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    @torch.no_grad()
    def test_lookup_preserves_real_eos_selection_and_correction_without_an_after_eos_forward(self):
        before = torch.get_rng_state().clone()

        def execute(history, proposal, emitted, mode):
            frame = self.frame()
            tokens, records, cache, pending = history, [], None, None
            generator, boundary = torch.Generator().manual_seed(17), UTF8.Utf8TextBoundary()
            stages, admissions = (), []
            with frame.activate():
                if mode != "serial":
                    self.ledger.on_reserve = lambda size, purpose: admissions.append((size, purpose))
                    try:
                        options = {"stop_after_eos": True} if mode == "terminal" else {}
                        if mode == "text":
                            options = {"stop_after_eos": True, "text_boundary": boundary}
                        pending = W.StandardReadoutRound.from_lookup(self.request(frame, tokens), depth=2,
                            stop_event=threading.Event(), **options)
                    finally:
                        self.ledger.on_reserve = None
                    self.rounds.append(pending)
                    self.assertEqual(pending.proposal, proposal)
                    stages = tuple(pending.stages)
                    self.assertEqual(len(stages), len(proposal) + (mode == "raw"))
                    self.assertFalse(any(stage.row.trial.committed for stage in stages))
                for index, expected_token in enumerate(emitted):
                    if pending is None:
                        request = self.request(frame, tokens, cache)
                        request.run(lambda: False)
                        logits, cache, state = request.take()
                        request.close()
                    else:
                        logits, cache, state = pending.deliver(torch.tensor([tokens]))
                    self.caches.append(cache)
                    G.commit_generation_result(state)
                    draw = SAMPLING.sample_native_token(logits, generator, temperature=.9, top_k=1, noise=.01,
                        text_boundaries=[boundary], remaining_tokens=4 - index)
                    token = int(draw[0].item())
                    self.assertEqual(token, expected_token)
                    boundary.accept(token)
                    records.append((self.fingerprint(logits), self.fingerprint(state), token,
                        struct.pack(">dd", *draw[1:]), self.fingerprint(generator.get_state()),
                        self.history(G.invocation_activity(self.decoder)), self.cache_bytes(cache),
                        boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended))
                    tokens += (token,)
                    if pending is not None and token != pending.proposal[index]:
                        # A rejected EOS must still yield the real corrective
                        # token, then the original continuation uses that prefix.
                        self.assertEqual(pending.proposal[index], 2)
                        pending.close(); pending = None
                    if boundary.ended:
                        self.assertEqual(index + 1, len(emitted))
                        if mode in ("terminal", "text"):
                            with self.assertRaisesRegex(ValueError, "original caller boundary"):
                                pending.deliver(torch.tensor([tokens]))
                        break
                if pending is not None: pending.close()
                self.assertEqual(tokens, history + emitted)
                self.assertTrue(all(stage.row.trial.committed for stage in stages[:len(proposal)]))
                if mode == "raw":  # Legacy callers still get the private post-EOS stage.
                    self.assertTrue(stages[-1].row.trial.closed)
                    self.assertFalse(stages[-1].row.trial.committed)
            return records, admissions

        cases = (
            (2, (1, 4, 2, 6, 1, 4), (2,), (2,)),
            (7, (1, 3, 7, 2, 4, 1, 3), (7, 2), (7, 7, 7)),
        )
        for preferred, history, proposal, emitted in cases:
            with self.subTest(proposal=proposal):
                self.setup_lookup_head(preferred=preferred)
                original, _ = execute(history, proposal, emitted, "serial")
                legacy, legacy_admissions = execute(history, proposal, emitted, "raw")
                actual, actual_admissions = execute(history, proposal, emitted, "terminal")
                text_result, text_admissions = execute(history, proposal, emitted, "text")
                self.assertEqual(actual, original)
                self.assertEqual(actual, legacy)
                self.assertEqual(text_result, original)
                prefix_admissions = lambda entries: sum(
                    purpose == "Standard private proposal-prefix input" for _, purpose in entries)
                self.assertEqual(prefix_admissions(legacy_admissions), len(proposal))
                self.assertEqual(prefix_admissions(actual_admissions), len(proposal) - 1)
                self.assertEqual(prefix_admissions(text_admissions), len(proposal) - 1)
                self.assertEqual(any(purpose == "Standard staged integer readout batch"
                    for _, purpose in actual_admissions), len(proposal) > 1)
                self.close_sources()
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    @torch.no_grad()
    def test_lookup_pricing_declines_losing_and_stale_drafts_without_admitting_staging(self):
        self.setup_lookup_head()
        history = (1, 3, 7, 7, 4, 1, 3)
        frame, stop = self.frame(), threading.Event()
        with frame.activate():
            request = self.request(frame, history)
            pricing = W.StandardLookupPricing(request)
            baseline = dict(self.ledger.held)
            with patch.object(S, "_graph_signature", side_effect=AssertionError("unpriced graph work")):
                self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop, pricing=pricing))
                for _ in range(2):
                    self.assertTrue(pricing.record_verified(request, depth=2, accepted=2,
                        plain_before_ns=240, staged_ns=770, plain_after_ns=242))
                self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop, pricing=pricing))
                stop.set()
                with self.assertRaisesRegex(InterruptedError, "before source read"):
                    W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop, pricing=pricing)
            self.assertFalse(request.running or request.done or request.closed)
            self.assertEqual(dict(self.ledger.held), baseline)
            self.assertIsNone(G.invocation_activity(self.decoder).pending)
            request.close()
        self.setup_lookup_head()  # Same geometry, different original parameter storage.
        other = self.frame()
        with other.activate():
            request = self.request(other, history)
            self.assertFalse(pricing.record_verified(request, depth=1, accepted=1,
                plain_before_ns=150, staged_ns=20, plain_after_ns=150))
            request.close()

    @torch.no_grad()
    def test_lookup_pricing_caps_only_draft_work_and_keeps_the_original_target(self):
        self.setup_lookup_head()
        history = (6, 1, 3, 7, 7, 4, 1, 3)

        def execute(priced):
            frame, stop = self.frame(), threading.Event()
            boundary, generator = UTF8.Utf8TextBoundary(), torch.Generator().manual_seed(17)
            tokens, cache, round_, records = history, None, None, []
            with frame.activate():
                if priced:
                    request = self.request(frame, history)
                    pricing = W.StandardLookupPricing(request, drafter_context_tokens=7)
                    for wrong_window in (None, 6):
                        self.assertFalse(pricing.record_verified(request, depth=2, accepted=2,
                            plain_before_ns=300, staged_ns=50, plain_after_ns=300,
                            drafter_context_tokens=wrong_window))
                    self.assertEqual(pricing._affordable_depth(request, 2), 0)
                    for _ in range(2):
                        self.assertTrue(pricing.record_verified(request, depth=2, accepted=2,
                            plain_before_ns=300, staged_ns=148, plain_after_ns=300, drafter_context_tokens=7))
                    self.assertEqual(pricing._affordable_depth(request, 2), 2)
                    # Only the deeper price qualifies, but it relies on a
                    # third (bonus) draw that this caller cannot consume.
                    with patch.object(S, "_graph_signature", side_effect=AssertionError("unavailable bonus")):
                        self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop,
                            text_boundary=boundary, remaining_tokens=2, pricing=pricing))
                    for _ in range(2):
                        self.assertTrue(pricing.record_verified(request, depth=1, accepted=1,
                            plain_before_ns=200, staged_ns=100, plain_after_ns=200, drafter_context_tokens=7))
                    self.assertEqual(pricing._affordable_depth(request, 2), 2)
                    with patch.object(S, "_graph_signature", side_effect=AssertionError("unpriced suffix work")):
                        self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop,
                            pricing=pricing, drafter_context_tokens=6))
                    round_ = W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop,
                        text_boundary=boundary, remaining_tokens=2, pricing=pricing)
                    self.rounds.append(round_)
                    self.assertEqual(round_.proposal, (7,))
                    self.assertEqual(len(round_.stages), 2)
                    # The issued shallow grant holds through measurement noise,
                    # but a losing checked round withdraws it immediately.
                    self.assertEqual(pricing._affordable_depth(request, 2), 1)
                    self.assertTrue(pricing.record_verified(request, depth=1, accepted=0,
                        plain_before_ns=100, staged_ns=110, plain_after_ns=100, drafter_context_tokens=7))
                    self.assertEqual(pricing._affordable_depth(request, 2), 2)
                for remaining in (2, 1):
                    if round_ is not None:
                        logits, cache, state = round_.deliver(torch.tensor([tokens]))
                    else:
                        request = self.request(frame, tokens, cache)
                        request.run(stop.is_set)
                        logits, cache, state = request.take()
                        request.close()
                    self.caches.append(cache)
                    G.commit_generation_result(state)
                    draw = SAMPLING.sample_native_token(logits, generator, temperature=.9, top_k=1, noise=.01,
                        text_boundaries=[boundary], remaining_tokens=remaining)
                    token = int(draw[0].item())
                    boundary.accept(token)
                    tokens += (token,)
                    records.append((self.fingerprint(logits), self.fingerprint(state), token,
                        struct.pack(">dd", *draw[1:]), self.fingerprint(generator.get_state()),
                        self.history(G.invocation_activity(self.decoder)), self.cache_bytes(cache), vars(boundary).copy()))
                if round_ is not None:
                    round_.close()
            return tokens, records

        before = torch.get_rng_state().clone()
        self.assertEqual(execute(True), execute(False))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    @torch.no_grad()
    def test_lookup_pricing_never_uses_a_nonterminal_bonus_for_a_proposed_eos(self):
        self.setup_lookup_head(preferred=2)
        frame, stop = self.frame(), threading.Event()
        with frame.activate():
            request = self.request(frame, (1, 4, 2, 6, 1, 4))
            pricing = W.StandardLookupPricing(request)
            for _ in range(2):
                self.assertTrue(pricing.record_verified(request, depth=1, accepted=1,
                    plain_before_ns=200, staged_ns=150, plain_after_ns=200))
            self.assertEqual(pricing._affordable_depth(request, 1), 1)
            self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=1, stop_event=stop,
                stop_after_eos=True, pricing=pricing))
            # No private target or shortened output was issued by pricing.
            self.assertFalse(request.done or request.closed)
            request.run(stop.is_set)
            logits, cache, state = request.take()
            self.caches.append(cache)
            try:
                G.commit_generation_result(state)
                token, *_ = self.sample(logits, torch.Generator().manual_seed(17))
                self.assertEqual(token.item(), 2)
            finally:
                request.close()

    @torch.no_grad()
    def test_finite_native_text_frontier_omits_only_the_unconsumable_final_successor(self):
        self.setup_lookup_head()

        def execute(history, proposal, remaining, staged):
            frame = self.frame()
            tokens, cache, round_ = history, None, None
            records, admissions = [], []
            generator, boundary = torch.Generator().manual_seed(17), UTF8.Utf8TextBoundary()
            with frame.activate():
                if staged:
                    self.ledger.on_reserve = lambda size, purpose: admissions.append((size, purpose))
                    try:
                        round_ = W.StandardReadoutRound.from_lookup(self.request(frame, tokens), depth=2,
                            stop_event=threading.Event(), text_boundary=boundary, remaining_tokens=remaining)
                    finally:
                        self.ledger.on_reserve = None
                    self.rounds.append(round_)
                    self.assertEqual(round_.proposal, proposal)
                    self.assertEqual(len(round_.stages), min(remaining, len(proposal) + 1))
                    self.assertFalse(any(stage.row.trial.committed for stage in round_.stages))
                for index in range(remaining):
                    if round_ is None:
                        request = self.request(frame, tokens, cache)
                        request.run(lambda: False)
                        logits, cache, state = request.take()
                        request.close()
                    else:
                        logits, cache, state = round_.deliver(torch.tensor([tokens]))
                    self.caches.append(cache)
                    G.commit_generation_result(state)
                    draw = SAMPLING.sample_native_token(logits, generator, temperature=.9, top_k=1, noise=.01,
                        text_boundaries=[boundary], remaining_tokens=remaining - index)
                    token = int(draw[0].item())
                    self.assertEqual(token, 7)
                    boundary.accept(token)
                    tokens += (token,)
                    records.append((self.fingerprint(logits), self.fingerprint(state), token,
                        struct.pack(">dd", *draw[1:]), self.fingerprint(generator.get_state()),
                        self.history(G.invocation_activity(self.decoder)), self.cache_bytes(cache), vars(boundary).copy()))
                if round_ is not None:
                    self.assertTrue(all(stage.row.trial.committed for stage in round_.stages))
                    with self.assertRaisesRegex(ValueError, "original caller boundary"):
                        round_.deliver(torch.tensor([tokens]))
                    round_.close()
            return records, admissions

        rng_before = torch.get_rng_state().clone()
        def learned_bytes():
            return self.fingerprint([(name, value.reshape(-1)) for name, value in self.decoder.named_buffers()])
        learned_before = learned_bytes()
        for remaining, following, proposal in ((1, 6, (7,)), (2, 6, (7, 6)),
                (2, 7, (7, 7)), (3, 7, (7, 7))):
            with self.subTest(remaining=remaining, proposal=proposal):
                history = (1, 3, 7, following, 4, 1, 3)
                original, _ = execute(history, proposal, remaining, False)
                actual, admissions = execute(history, proposal, remaining, True)
                self.assertEqual(actual, original)
                successors = sum(purpose == "Standard private proposal-prefix input" for _, purpose in admissions)
                self.assertEqual(successors, min(remaining - 1, len(proposal)))
                self.assertEqual(any(purpose == "Standard staged integer readout batch"
                    for _, purpose in admissions), successors > 0)
                self.close_sources()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        self.assertEqual(learned_bytes(), learned_before)

    @torch.no_grad()
    def test_finite_frontier_keeps_stop_at_its_last_required_original_head(self):
        self.setup_lookup_head()
        frame, stop = self.frame(), threading.Event()
        boundary = UTF8.Utf8TextBoundary()
        original = vars(boundary).copy()
        baseline_leases = dict(self.ledger.held)
        heads, closed_stages = [], []
        original_finish, original_close = S.DeferredReadout.finish, W.StandardReadoutRound.close

        def finish_then_stop(row):
            output = original_finish(row)
            heads.append(True)
            stop.set()
            return output

        def observe_close(round_):
            stages = tuple(round_.stages)
            original_close(round_)
            if stages:
                closed_stages.extend((stage.row.trial.closed, stage.row.trial.committed) for stage in stages)

        with frame.activate(), patch.object(S.DeferredReadout, "finish", finish_then_stop), \
                patch.object(W.StandardReadoutRound, "close", observe_close):
            request = self.request(frame, (1, 3, 7, 7, 4, 1, 3))
            with self.assertRaisesRegex(InterruptedError, "before its original-shaped head"):
                W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop, text_boundary=boundary,
                    remaining_tokens=2)
        self.assertEqual(len(heads), 1)
        self.assertEqual(closed_stages, [(True, False), (True, False)])
        self.assertEqual(vars(boundary), original)
        self.close_sources()
        self.assertEqual(self.ledger.held, baseline_leases)

    @torch.no_grad()
    def test_text_lookup_prunes_before_target_and_late_frontier_change_declines(self):
        first = 0xA0 + 3
        self.setup_lookup_head(preferred=first)
        with F.N.native_packed_initialization(torch.Generator().manual_seed(91)):
            self.decoder.embedding = F.N.PackedAdaptiveTernaryEmbedding(261, 2, padding_idx=0)
        self.decoder.eval()
        frame, stop = self.frame(), threading.Event()
        boundary = UTF8.Utf8TextBoundary()
        boundary.accept(0xE0 + 3)
        original = vars(boundary).copy()
        with frame.activate():
            # The ASCII draft cannot be sampled at this live frontier.
            request = self.request(frame, (1, 3, 7, 6, 4, 1, 3))
            requests = []
            self.ledger.on_reserve = lambda size, purpose: requests.append((size, purpose))
            self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2,
                stop_event=stop, text_boundary=boundary))
            self.assertEqual([purpose for _, purpose in requests], ["Standard private current-token lookup scratch"])
            self.assertIsNone(G.invocation_activity(self.decoder).pending)
            self.assertEqual(vars(boundary), original)

            history = (1, 3, first, 7, 4, 1, 3)
            request = self.request(frame, history)
            requests.clear()
            self.ledger.on_release = lambda *_args: boundary.accept(first)
            self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2,
                stop_event=stop, text_boundary=boundary))
            self.ledger.on_release = None
            self.assertEqual([purpose for _, purpose in requests], ["Standard private current-token lookup scratch"])
            self.assertEqual(boundary.remaining, 1)
            boundary.__dict__.update(original)

            requests.clear()
            round_ = W.StandardReadoutRound.from_lookup(request, depth=2,
                stop_event=stop, text_boundary=boundary)
            self.rounds.append(round_)
            self.assertEqual(round_.proposal, (first,))
            self.assertEqual(len(round_.stages), 2)
            self.assertEqual(sum(purpose == "Standard private proposal-prefix input" for _, purpose in requests), 1)
            self.assertEqual(vars(boundary), original)
            self.ledger.on_reserve = None
            stop.set()
            with self.assertRaisesRegex(InterruptedError, "stopped before delivery"):
                round_.deliver(torch.tensor([history]))
            self.assertEqual(round_.next, 0)
            trials = [stage.row.trial for stage in round_.stages]
            round_.close()
            self.assertTrue(all(trial.closed and not trial.committed for trial in trials))
            self.assertEqual(vars(boundary), original)

    @torch.no_grad()
    def test_lookup_miss_foreign_context_and_stop_never_start_a_target(self):
        self.setup_lookup_head()
        frame = self.frame()
        stop = threading.Event()
        with frame.activate():
            request = self.request(frame, (1, 3, 5, 7, 8))
            activity = G.invocation_activity(self.decoder)
            source = activity.source
            self.assertIsNone(W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop))
            self.assertIs(activity.source, source)
            self.assertFalse(request.closed or request.done or request.running)
            self.assertIsNone(activity.pending)
            revised = R.NativeForwardRequest(self.decoder, request.window, None, None, use_cache=True,
                prefix_coordinates=(0, 0, "one other source revision"))
            self.ledger.on_reserve = lambda *_args: self.fail("unreviewed context reached lookup admission")
            self.assertIsNone(W.StandardReadoutRound.from_lookup(revised, depth=2, stop_event=stop))
            self.ledger.on_reserve = None
            stop.set()
            with self.assertRaisesRegex(InterruptedError, "before source read"):
                W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop)
            self.assertFalse(request.closed or request.done or request.running)
            self.assertIs(activity.source, source)
            self.assertIsNone(activity.pending)

    @torch.no_grad()
    def test_lookup_stop_with_failed_scratch_release_keeps_original_source_and_owner(self):
        self.setup_lookup_head()
        frame, stop = self.frame(), threading.Event()
        with frame.activate():
            request = self.request(frame, (1, 3, 7, 7, 4, 1, 3))
            activity = G.invocation_activity(self.decoder)
            original = activity.source
            before = dict(self.ledger.held)
            def stop_with_pending_release(_size, purpose):
                if purpose == "Standard private current-token lookup scratch":
                    stop.set()
                    self.ledger.release_fault = True
            self.ledger.on_reserve = stop_with_pending_release
            try:
                with self.assertRaisesRegex(InterruptedError, "before proposals") as caught:
                    W.StandardReadoutRound.from_lookup(request, depth=2, stop_event=stop)
                promise = caught.exception.retirement_owner
                self.assertIsInstance(caught.exception.cleanup_error, H.GenerationHistoryCustodyError)
                self.assertIs(caught.exception.cleanup_error.retirement_owner, promise)
                self.assertIsNotNone(promise.lease)
                self.assertEqual(len(self.ledger.held), len(before) + 1)
                self.assertFalse(request.done or request.closed)
                self.assertIs(activity.source, original)
                self.assertIsNone(activity.pending)
            finally:
                self.ledger.on_reserve = None
                self.ledger.release_fault = False
            promise.close()
            self.assertEqual(before, self.ledger.held)

    @torch.no_grad()
    def test_round_stop_with_refused_retirement_retains_original_owner(self):
        self.assert_round_stop_keeps_retry_owner(successor=False)

    @torch.no_grad()
    def test_unattached_successor_stop_keeps_same_private_resources_for_retry(self):
        self.assert_round_stop_keeps_retry_owner(successor=True)

    def assert_round_stop_keeps_retry_owner(self, *, successor):
        frame = self.frame()
        request = self.request(frame)
        stop = InterruptedError("exact staged construction Stop")
        owners = []
        close_round = W.StandardReadoutRound.close

        def record_close(round_):
            if not owners:
                owners.append(round_)
                self.rounds.append(round_)
            return close_round(round_)

        def interrupt():
            self.ledger.release_fault = True
            raise stop

        def stopped():
            if not successor and request.closed and request.taken:
                interrupt()
            return False

        def when_reserving(_size, purpose):
            if successor and purpose == "Standard private proposal-prefix input":
                interrupt()

        with frame.activate(), patch.object(W.StandardReadoutRound, "close", record_close):
            original = G.invocation_activity(self.decoder)
            self.ledger.on_reserve = when_reserving
            try:
                with self.assertRaises(InterruptedError) as caught:
                    W.StandardReadoutRound(request, (7,) if successor else (2,), stopped,
                                           _terminal_proposal=not successor)
                self.assertIs(caught.exception, stop)
                round_ = caught.exception.staged_retirement_owner
                self.assertIs(round_, owners[0])
                self.assertIs(stop.staged_cleanup_error, stop.__cause__)
                self.assertFalse(round_.closed)
                self.assertEqual(len(round_.stages), 2 if successor else 1)
                self.assertIs(frame.state_for(self.decoder)[G.ACTIVITY_FIELD], original)
                self.assertEqual(round_.next, 0)
                self.assertFalse(round_.stages[0].row.trial.committed)
                if successor:
                    child = round_.stages[1]
                    self.assertIsNone(child.request)
                    self.assertIsNotNone(child.cache_fork)
                    self.assertIsNotNone(child.frame)
            finally:
                self.ledger.on_reserve = None
                self.ledger.release_fault = False
            round_.close()
            self.assertTrue(round_.closed)
            self.assertEqual(round_.stages, [])

    @torch.no_grad()
    def test_declined_root_capture_leaves_original_request_available(self):
        frame = self.frame()
        request = self.request(frame)
        before = dict(self.ledger.held)
        decline = ValueError("unqualified capture")
        with frame.activate(), patch.object(S, "StandardReadoutCapture", side_effect=decline):
            with self.assertRaises(ValueError) as caught:
                W.StandardReadoutRound(request, (2,), lambda: False, _terminal_proposal=True)
            self.assertIs(caught.exception, decline)
            self.assertFalse(request.running or request.done or request.closed)
            self.assertTrue(request.owner_unchanged())
            self.assertIsNone(G.invocation_activity(self.decoder).pending)
        self.assertEqual(self.ledger.held, before)

    @torch.no_grad()
    def test_closed_successor_cache_is_not_repeated_after_fork_lease_refuses(self):
        frame = self.frame()
        request = self.request(frame)
        with frame.activate():
            round_ = W.StandardReadoutRound(request, (7,), lambda: False)
            self.rounds.append(round_)
            stage = round_.stages[-1]
            fork = stage.cache_fork
            cache = fork.cache
            self.assertIs(stage.cache, cache)
            release_error = F.Pressure("late fork release acknowledgement missing")
            lease = fork.leases[-1]
            original_release = lease.release
            attempts = []

            def acknowledge():
                attempts.append(lease)
                if len(attempts) == 1:
                    raise release_error
                return original_release()

            with patch.object(cache, "close", wraps=cache.close) as close, \
                    patch.object(lease, "release", side_effect=acknowledge):
                with self.assertRaises(F.Pressure) as caught:
                    round_.close()
                self.assertIs(caught.exception, release_error)
                self.assertIs(stage.cache_fork, fork)
                self.assertIsNone(fork.cache)
                self.assertIsNone(stage.cache)
                round_.close()
                self.assertTrue(round_.closed and fork.closed)
                self.assertEqual(attempts, [lease, lease])
                close.assert_called_once_with()

    @staticmethod
    def fingerprint(value):
        # Independent genuine histories deliberately have different native
        # storage identities. Compare all closed data/metadata bytes instead
        # of mistaking those independent owned addresses for a difference.
        import hashlib
        digest = hashlib.sha256()
        def visit(value):
            if type(value) is torch.Tensor:
                digest.update(str((tuple(value.shape), str(value.dtype))).encode())
                digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
            elif type(value) is dict:
                for key in sorted(value): digest.update(key.encode()); visit(value[key])
            elif type(value) in (tuple, list):
                for item in value: visit(item)
            else: digest.update(repr(value).encode())
        visit(value)
        return digest.hexdigest()

    @classmethod
    def history(cls, activity):
        return cls.fingerprint(activity.history.record())

    @classmethod
    def cache_bytes(cls, cache):
        return cls.fingerprint({"length": cache.length, "hiddenSum": cache.hidden_sum, "memory": cache.memory_hidden,
            "neural": cache.neural_state,
            "workspace": [(chunk.queries, chunk.mass, chunk.weighted_values) for chunk in cache.workspace],
            "attention": [(layer.key, layer.value) for layer in cache.attention]})

    @staticmethod
    def sample(logits, generator):
        return SAMPLING.sample_native_token(logits, generator, temperature=.9, top_k=1, noise=.01,
            text_boundaries=None, remaining_tokens=4)

    @torch.no_grad()
    def test_real_cow_bodies_batched_head_actual_commit_then_native_sampler_match_serial(self):
        ordinary, actual = self.frame(), self.frame()
        baseline, tokens, cache = [], [1, 3], None
        generator = torch.Generator().manual_seed(17)
        for _ in range(3):
            request = self.request(ordinary, tuple(tokens), cache)
            with ordinary.activate():
                request.run(lambda: False)
                logits, cache, state = request.take(); self.caches.append(cache)
                request.close()
                trial = state._standard_regional_trial
                G.commit_generation_result(state)
                self.assertTrue(trial.committed)
                sampled = self.sample(logits, generator)
                baseline.append((logits.clone(), state.clone(), sampled,
                    generator.get_state().clone(), self.history(G.invocation_activity(self.decoder)), self.cache_bytes(cache)))
                tokens.append(int(sampled[0].item()))
        self.assertEqual(tokens, [1, 3, 7, 7, 7])
        request = self.request(actual)
        with actual.activate():
            round = W.StandardReadoutRound(request, (7, 7), lambda: False); self.rounds.append(round)
            self.assertFalse(any(stage.row.trial.committed for stage in round.stages))
            self.assertIs(actual.state_for(self.decoder)[G.ACTIVITY_FIELD], round.stages[0].capture.activity)
            generator = torch.Generator().manual_seed(17)
            tokens = [1, 3]
            for index, expected in enumerate(baseline):
                logits, cache, state = round.deliver(torch.tensor([tokens], dtype=torch.long)); self.caches.append(cache)
                trial = state._standard_regional_trial
                self.assertFalse(trial.committed)
                self.assertIs(actual.state_for(self.decoder)[G.ACTIVITY_FIELD].pending, trial)
                # Exactly the genuine original commit boundary, before the
                # unchanged native sampler is invoked for this actual prefix.
                G.commit_generation_result(state)
                sampled = self.sample(logits, generator)
                self.assertTrue(torch.equal(logits.view(torch.uint8), expected[0].view(torch.uint8)))
                self.assertTrue(torch.equal(state.view(torch.uint8), expected[1].view(torch.uint8)))
                self.assertTrue(torch.equal(sampled[0], expected[2][0]))
                self.assertEqual(sampled[1:], expected[2][1:])
                self.assertTrue(torch.equal(generator.get_state(), expected[3]))
                self.assertEqual(self.history(G.invocation_activity(self.decoder)), expected[4])
                self.assertEqual(self.cache_bytes(cache), expected[5])
                tokens.append(int(sampled[0].item()))
            with self.assertRaises(ValueError): round.deliver(torch.tensor([tokens]))
            round.close()

    @torch.no_grad()
    def test_actual_tiny_attention_kv_cow_stays_bit_exact_at_every_accepted_prefix(self):
        config = self.decoder.config
        config.d_ff, config.n_heads, config.dropout = 4, 1, 0.
        with F.N.native_packed_initialization(torch.Generator().manual_seed(71)):
            self.decoder.blocks = torch.nn.ModuleList([F.N.DecoderBlock(config)])
        self.decoder.eval()
        self.test_real_cow_bodies_batched_head_actual_commit_then_native_sampler_match_serial()

    @torch.no_grad()
    def test_tree_uses_only_committed_actual_prefixes_with_first_duplicate_rule(self):
        config = self.decoder.config
        config.d_ff, config.n_heads, config.dropout = 4, 1, 0.
        with F.N.native_packed_initialization(torch.Generator().manual_seed(71)):
            self.decoder.blocks = torch.nn.ModuleList([F.N.DecoderBlock(config)])
            self.decoder.experts = torch.nn.ModuleList([F.N.TernaryExpert(2, 4) for _ in range(2)])
            self.decoder.expert_prototypes = torch.nn.ModuleList([F.N.PackedAdaptiveBitLinear(2, 1) for _ in range(2)])
        # Both pathways really contribute to each target's causal routing;
        # the previous one-expert fixture couldn't detect overlap errors.
        for route in self.decoder.expert_prototypes: route.fill_ternary_(0)
        self.decoder.experts[0].network.down.fill_ternary_(1)
        self.decoder.experts[1].network.down.fill_ternary_(-1)
        self.decoder.eval()
        branch_rows = {}

        def execute(use_tree):
            frame, tokens, cache = self.frame(), (1, 3), None
            generator = torch.Generator().manual_seed(17)
            result = []
            with frame.activate():
                if use_tree:
                    stop = threading.Event()
                    pending = W.StandardReadoutRound.from_tree(self.request(frame),
                        (6, 7, 7, 5, 7, 3, 6), (-1, -1, -1, 0, 1, 2, 4),
                        stop_event=stop, batched_qkv=use_tree == "batch")
                    self.rounds.append(pending)
                    self.assertEqual(pending.batched_qkv_rows, 2 if use_tree == "batch" else 0)
                    self.assertEqual([tuple(stage.request.window[0].tolist()) for stage in pending.stages],
                        [(1, 3), (1, 3, 6), (1, 3, 7), (1, 3, 6, 5), (1, 3, 7, 7), (1, 3, 7, 7, 6)])
                    for stage in pending.stages:
                        key = tuple(stage.request.window[0].tolist())
                        row = (self.fingerprint(stage.logits), self.fingerprint(stage.state), self.cache_bytes(stage.cache))
                        if use_tree == "batch": self.assertEqual(row, branch_rows[key])
                        else: branch_rows[key] = row
                    trials = [stage.row.trial for stage in pending.stages]
                    self.assertFalse(any(trial.committed for trial in trials))
                    stop.set()
                    with self.assertRaisesRegex(InterruptedError, "stopped before delivery"):
                        pending.deliver(torch.tensor([tokens], dtype=torch.long))
                    self.assertEqual(pending.next, 0)
                    self.assertFalse(any(trial.committed for trial in trials))
                    stop.clear()
                for index in range(4):
                    if use_tree and index == 3:
                        # The real draw misses this subtree. Retire the paid
                        # losers and resume serial from the accepted owner.
                        accepted = G.invocation_activity(self.decoder)
                        with self.assertRaisesRegex(ValueError, "no tree child"):
                            pending.deliver(torch.tensor([tokens], dtype=torch.long))
                        pending.close()
                        self.assertIs(G.invocation_activity(self.decoder), accepted)
                        self.assertEqual([trial.committed for trial in trials], [True, False, True, False, True, False])
                        self.assertTrue(all(trial.closed for trial in trials))
                    if use_tree and index < 3:
                        if index == 1:
                            accepted = G.invocation_activity(self.decoder)
                            # A wrong label naming an existing sibling must
                            # not adopt it in place of the actual full window.
                            with self.assertRaisesRegex(ValueError, "actual prefix"):
                                pending.deliver(torch.tensor([tokens], dtype=torch.long), target_pick=6)
                            self.assertIs(G.invocation_activity(self.decoder), accepted)
                        if index == 2:
                            # A matching last token from another branch is not
                            # authority to adopt that other branch's history.
                            accepted = G.invocation_activity(self.decoder)
                            for wrong in ((1, 3, 6, 7), (1, 3, 7, 5)):
                                with self.assertRaisesRegex(ValueError, "actual prefix"):
                                    pending.deliver(torch.tensor([wrong], dtype=torch.long))
                                self.assertIs(G.invocation_activity(self.decoder), accepted)
                        logits, cache, state = pending.deliver(torch.tensor([tokens], dtype=torch.long),
                            target_pick=tokens[-1] if index else None)
                        if index == 0:
                            with self.assertRaisesRegex(ValueError, "committed original predecessor"):
                                pending.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long))
                        self.assertFalse(state._standard_regional_trial.committed)
                    else:
                        request = self.request(frame, tokens, cache)
                        request.run(lambda: False)
                        logits, cache, state = request.take()
                        request.close()
                    self.caches.append(cache)
                    G.commit_generation_result(state)
                    self.assertEqual(self.decoder.last_expert_activation["scheduledExperts"], 2)
                    sampled = self.sample(logits, generator)
                    token = int(sampled[0].item())
                    result.append((self.fingerprint(logits), self.fingerprint(state), token, sampled[1:],
                        self.fingerprint(generator.get_state()), self.history(G.invocation_activity(self.decoder)),
                        self.cache_bytes(cache)))
                    tokens += (token,)
                self.assertEqual(tokens, (1, 3, 7, 7, 7, 7))
            return result

        global_rng = torch.get_rng_state().clone()
        serial = execute(False)
        self.assertEqual(execute(True), serial)
        qkv_tiles = []
        prepare = P.PreparedStandardReadouts.__init__
        def count_qkv(prepared, rows, *, _qkv=False):
            prepare(prepared, rows, _qkv=_qkv)
            if _qkv:
                self.assertIs(prepared.owner, self.decoder.blocks[0].attention.qkv)
                qkv_tiles.extend(tile.shape[0] for tile in prepared.tiles)
        with patch.object(P.PreparedStandardReadouts, "__init__", count_qkv):
            self.assertEqual(execute("batch"), serial)
        self.assertEqual(qkv_tiles, [2])  # One real packed dot call, two sibling rows.
        fitted = importlib.import_module(F.PACKAGE + ".fitted_standard_projection")
        route_shapes = []
        def replay(function, inputs, signs, strengths, width, rows, owner):
            self.assertIs(owner, self.decoder.blocks[0].attention.qkv)
            route_shapes.append(tuple(inputs.shape))
            return function(inputs, signs, strengths, width, rows, validate_reserved=False)
        with fitted.FittedProjectionScope(object(), lambda: False).activate(), \
                patch.object(fitted, "replay_fitted_projection", replay):
            self.assertEqual(execute("batch"), serial)
        self.assertEqual(route_shapes, [(2, 2)])  # Wiring control, not accelerator timing.
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    @torch.no_grad()
    def test_qkv_batch_refusal_retires_private_siblings_before_ordinary_forward(self):
        from engine.omni_core.offload import NeuralStateResourcePause
        config = self.decoder.config
        config.d_ff, config.n_heads, config.dropout = 4, 1, 0.
        with F.N.native_packed_initialization(torch.Generator().manual_seed(71)):
            self.decoder.blocks = torch.nn.ModuleList([F.N.DecoderBlock(config)])
        self.decoder.eval()
        for stopping in (False, True):
            frame, stop = self.frame(), threading.Event()
            with self.subTest(stopping=stopping), frame.activate():
                request = self.request(frame)
                activity = G.invocation_activity(self.decoder)
                source, held = activity.source, dict(self.ledger.held)

                def refuse(_, purpose):
                    if purpose == "Standard staged QKV sibling frontend":
                        if stopping: stop.set()
                        else: raise NeuralStateResourcePause("fixture QKV refused", {})

                self.ledger.on_reserve = refuse
                try:
                    with self.assertRaises(InterruptedError if stopping else NeuralStateResourcePause):
                        W.StandardReadoutRound.from_tree(request, (6, 7), (-1, -1),
                            stop_event=stop, batched_qkv=True)
                finally:
                    self.ledger.on_reserve = None
                self.assertEqual(self.ledger.held, held)
                self.assertIs(activity.source, source)
                self.assertIsNone(activity.pending)
                ordinary = R.NativeForwardRequest(self.decoder, request.window, None, None, use_cache=True)
                ordinary.run(lambda: False)
                _, cache, state = ordinary.take(); self.caches.append(cache)
                G.commit_generation_result(state)
                ordinary.close()

    @torch.no_grad()
    def test_staged_tree_observation_scope_does_not_escape_to_the_accepted_caller(self):
        from contextlib import contextmanager

        paging = importlib.import_module(F.PACKAGE + ".native_core_paging")
        original = paging.suppress_router_transmission_observation
        observed = []

        @contextmanager
        def watch():
            with original():
                observed.append(paging.router_transmission_observation_enabled())
                yield

        frame = self.frame()
        with frame.activate(), patch.object(paging, "suppress_router_transmission_observation", watch):
            previous = torch.tensor([[-4., 5.]])
            self.decoder.last_generation_neural_state = previous
            request = self.request(frame)
            staged = W.StandardReadoutRound.from_tree(request, (6, 7), (-1, -1), stop_event=threading.Event())
            self.rounds.append(staged)
            self.assertGreaterEqual(len(observed), 3)
            self.assertFalse(any(observed))
            self.assertTrue(paging.router_transmission_observation_enabled())
            self.assertIs(self.decoder.last_generation_neural_state, previous)
            trials = [stage.row.trial for stage in staged.stages]
            self.assertFalse(any(trial.committed for trial in trials))
            _logits, cache, state = staged.deliver(request.window)
            self.caches.append(cache)
            self.assertIs(self.decoder.last_generation_neural_state, state)
            G.commit_generation_result(state)
            staged.close()
            self.assertEqual([trial.committed for trial in trials], [True, False, False])
            self.assertTrue(paging.router_transmission_observation_enabled())

    @torch.no_grad()
    def test_abandoning_staged_root_keeps_caller_metadata_and_original_activity(self):
        frame = self.frame()
        with frame.activate():
            request = self.request(frame)
            activity = G.invocation_activity(self.decoder)
            previous = torch.tensor([[-4., 5.]])
            self.decoder.last_generation_neural_state = previous
            root = activity.history._root
            staged = W.StandardReadoutRound.from_tree(request, (6,), (-1,), stop_event=threading.Event())
            self.rounds.append(staged)
            trial = staged.stages[0].row.trial
            self.assertIs(activity.pending, trial)
            self.assertIs(self.decoder.last_generation_neural_state, previous)
            staged.close()
            self.assertTrue(trial.closed)
            self.assertFalse(trial.committed)
            self.assertIsNone(activity.pending)
            self.assertIs(activity.history._root, root)
            self.assertIs(self.decoder.last_generation_neural_state, previous)

    @torch.no_grad()
    def test_stop_before_head_carrier_detaches_only_the_unpublished_root(self):
        frame, trials = self.frame(), []
        stop = InterruptedError("Stop before the original head issues its carrier")

        def stop_after_trial(_decoder, _normalized, trial):
            trials.append(trial)
            raise stop

        with frame.activate(), patch.object(S, "standard_readout", stop_after_trial):
            request = self.request(frame)
            activity = G.invocation_activity(self.decoder)
            root = activity.history._root
            with self.assertRaises(InterruptedError) as caught:
                W.StandardReadoutRound.from_tree(request, (6,), (-1,), stop_event=threading.Event())
            self.assertIs(caught.exception, stop)
            self.assertEqual(len(trials), 1)
            self.assertTrue(trials[0].closed)
            self.assertFalse(trials[0].committed)
            self.assertIsNone(activity.pending)
            self.assertIs(activity.history._root, root)

    @torch.no_grad()
    def test_existing_root_cache_is_never_borrowed_and_stays_live_for_ordinary_work(self):
        frame = self.frame()
        with frame.activate():
            first = self.request(frame)
            first.run(lambda: False)
            _logits, cache, state = first.take()
            first.close()
            self.caches.append(cache)
            G.commit_generation_result(state)
            request = self.request(frame, (1, 3, 7), cache)
            activity = G.invocation_activity(self.decoder)
            root, retained = activity.history._root, self.cache_bytes(cache)
            loans = dict(self.ledger.held)
            for offer in (lambda: W.StandardReadoutRound(request, (7,), lambda: False),
                    lambda: W.StandardReadoutRound.from_tree(request, (7,), (-1,), stop_event=threading.Event())):
                with self.assertRaisesRegex(ValueError, "cannot borrow the caller's retained cache"):
                    offer()
                self.assertIs(request.cache, cache)
                self.assertFalse(request.running or request.done or request.closed)
                self.assertEqual(self.cache_bytes(cache), retained)
                self.assertEqual(dict(self.ledger.held), loans)
                self.assertIs(activity.history._root, root)
                self.assertIsNone(activity.pending)
            request.run(lambda: False)
            _logits, advanced, state = request.take()
            request.close()
            self.caches.append(advanced)
            G.commit_generation_result(state)
            self.assertEqual(advanced.length, 3)

    @torch.no_grad()
    def test_tree_bounds_depth_not_sibling_count_and_declines_bad_nodes_before_work(self):
        self.decoder.config.max_seq_len = 3
        frame = self.frame()
        with frame.activate():
            request, stop = self.request(frame), threading.Event()
            accepted = G.invocation_activity(self.decoder)
            baseline = dict(self.ledger.held)
            for tokens, parents in (((7,), (0,)), ((7, 6), (-1, 1)), ((7, 6), (-1, -2)),
                    ((7, 6), (-1, 0)), ((7,), (False,)), ((True,), (-1,)), ((7,) * 25, (-1,) * 25)):
                with self.assertRaises(ValueError):
                    W.StandardReadoutRound.from_tree(request, tokens, parents, stop_event=stop)
                self.assertEqual(self.ledger.held, baseline)
                self.assertIs(G.invocation_activity(self.decoder), accepted)
                self.assertFalse(request.running or request.done or request.closed)
            pending = W.StandardReadoutRound.from_tree(request, (4, 6, 7), (-1, -1, -1), stop_event=stop)
            self.rounds.append(pending)
            self.assertEqual(len(pending.stages), 4)
            pending.close()
            self.assertTrue(pending.closed)

    @torch.no_grad()
    def test_tree_does_not_dispatch_matching_for_a_late_effectful_mode(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        visits = []

        class Observe(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                visits.append(function)
                return function(*args, **({} if kwargs is None else kwargs))

        frame = self.frame()
        with frame.activate():
            pending = W.StandardReadoutRound.from_tree(self.request(frame),
                (6, 7), (-1, -1), stop_event=threading.Event())
            self.rounds.append(pending)
            logits, cache, state = pending.deliver(torch.tensor([[1, 3]], dtype=torch.long))
            self.caches.append(cache)
            G.commit_generation_result(state)
            sample = self.sample(logits, torch.Generator().manual_seed(17))
            window = torch.tensor([[1, 3, int(sample[0].item())]], dtype=torch.long)
            accepted = G.invocation_activity(self.decoder)
            with self.assertRaisesRegex(ValueError, "prefix/source controls"), Observe():
                pending.deliver(window)
            self.assertEqual(visits, [])
            self.assertIs(G.invocation_activity(self.decoder), accepted)
            _, cache, state = pending.deliver(window)
            self.caches.append(cache)
            G.commit_generation_result(state)

    @torch.no_grad()
    def test_tree_loser_retirement_refusal_keeps_unselected_loan_and_accepted_owner(self):
        frame = self.frame()
        with frame.activate():
            pending = W.StandardReadoutRound.from_tree(self.request(frame),
                (7, 6), (-1, -1), stop_event=threading.Event())
            self.rounds.append(pending)
            first, winner, loser = pending.stages
            logits, cache, state = pending.deliver(torch.tensor([[1, 3]], dtype=torch.long))
            self.caches.append(cache)
            G.commit_generation_result(state)
            draw = self.sample(logits, torch.Generator().manual_seed(17))
            self.assertEqual(int(draw[0].item()), 7)
            _, cache, state = pending.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long))
            self.caches.append(cache)
            G.commit_generation_result(state)

            accepted = G.invocation_activity(self.decoder)
            kept, kept_history = self.cache_bytes(cache), self.history(accepted)
            fork, trial = loser.cache_fork, loser.row.trial
            loan, first_trial, winning_trial = fork.leases[-1], first.row.trial, winner.row.trial
            release = loan.release
            stop = InterruptedError("selected-case loser COW release stopped")
            seen = []

            def lose_once():
                seen.append(loan)
                if len(seen) == 1: raise stop
                return release()

            with patch.object(loan, "release", side_effect=lose_once):
                with self.assertRaises(InterruptedError) as failed:
                    pending.close()
                self.assertIs(failed.exception, stop)
                self.assertIs(loser.cache_fork, fork)
                self.assertIs(fork.leases[-1], loan)
                self.assertFalse(trial.committed or pending.closed)
                self.assertIs(G.invocation_activity(self.decoder), accepted)
                stop.__traceback__ = None
                pending.close()
            self.assertTrue(pending.closed and trial.closed and not trial.committed)
            self.assertTrue(first_trial.committed and winning_trial.committed)
            self.assertIs(G.invocation_activity(self.decoder), accepted)
            self.assertEqual((self.history(accepted), self.cache_bytes(cache)), (kept_history, kept))
            self.assertEqual(seen, [loan, loan])

    @torch.no_grad()
    def test_no_successor_handoff_before_actual_commit_and_no_wrong_prefix_adoption(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            round = W.StandardReadoutRound(request, (7,), lambda: False); self.rounds.append(round)
            _logits, cache, state = round.deliver(torch.tensor([[1, 3]], dtype=torch.long)); self.caches.append(cache)
            original = G.invocation_activity(self.decoder)
            with self.assertRaisesRegex(ValueError, "committed original predecessor"):
                round.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long))
            self.assertIs(G.invocation_activity(self.decoder), original)
            G.commit_generation_result(state)
            with self.assertRaisesRegex(ValueError, "actual prefix"):
                round.deliver(torch.tensor([[1, 3, 6]], dtype=torch.long))
            self.assertIs(G.invocation_activity(self.decoder), original)
            _logits, cache, state = round.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long)); self.caches.append(cache)
            G.commit_generation_result(state)

    @torch.no_grad()
    def test_failed_predecessor_release_never_delivers_or_installs_successor(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            round_ = W.StandardReadoutRound(request, (7,), lambda: False); self.rounds.append(round_)
            logits, cache, state = round_.deliver(torch.tensor([[1, 3]], dtype=torch.long)); self.caches.append(cache)
            G.commit_generation_result(state)
            generator = torch.Generator().manual_seed(17)
            self.assertEqual(int(self.sample(logits, generator)[0].item()), 7)
            rng, global_rng = generator.get_state().clone(), torch.get_rng_state().clone()
            parent = frame.state_for(self.decoder)
            prior = parent[G.ACTIVITY_FIELD]
            stage = round_.stages[1]
            child = stage.request.invocation.state_for(self.decoder)
            activity, trial = child[G.ACTIVITY_FIELD], stage.row.trial
            source = prior.source
            custody, lease = source._custody, source._custody.lease
            exact_release = lease.release
            fault = F.Pressure("exact predecessor release acknowledgement missing")
            attempts = []
            def acknowledge():
                attempts.append(lease)
                if len(attempts) < 3: raise fault
                return exact_release()
            prefix = torch.tensor([[1, 3, 7]], dtype=torch.long)
            with patch.object(lease, "release", side_effect=acknowledge):
                try:
                    with self.assertRaises(F.R.StandardRegionalCleanupError) as caught:
                        round_.deliver(prefix)
                    self.assertIs(caught.exception.__cause__, fault)
                    self.assertIs(caught.exception.retirement_owner, custody.runtime)
                    self.assertIs(caught.exception.staged_retirement_owner, round_)
                    self.assertIs(parent[G.ACTIVITY_FIELD], prior)
                    self.assertIs(child[G.ACTIVITY_FIELD], activity)
                    self.assertEqual(round_.next, 1)
                    self.assertFalse(stage.delivered or trial.committed)
                    self.assertEqual(round_.retired, [prior]); self.assertIs(custody.lease, lease)
                    with self.assertRaisesRegex(ValueError, "original caller boundary"): round_.deliver(prefix)
                    self.assertEqual(attempts, [lease])
                    with self.assertRaises(F.R.StandardRegionalCleanupError) as cleanup:
                        round_.close()
                    self.assertIs(cleanup.exception.__cause__, fault)
                    self.assertIs(parent[G.ACTIVITY_FIELD], prior)
                    self.assertTrue(trial.closed and not trial.committed)
                    # Child history shares the regional runtime's retirement
                    # queue. A repeated refusal also withholds its close ACK.
                    self.assertIs(child[G.ACTIVITY_FIELD], activity)
                    self.assertIsNone(stage.cache)
                    self.assertEqual(round_.retired, [prior]); self.assertIs(custody.lease, lease)
                    round_.close()
                    self.assertTrue(round_.closed and prior.closed and activity.closed)
                    self.assertNotIn(G.ACTIVITY_FIELD, parent)
                    self.assertNotIn(G.ACTIVITY_FIELD, child)
                    self.assertEqual(attempts, [lease, lease, lease])
                    self.assertIsNone(custody.lease)
                    self.assertTrue(torch.equal(generator.get_state(), rng))
                    self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))
                finally:
                    fault.__traceback__ = None

    @torch.no_grad()
    def test_late_stop_or_prefix_change_never_adopts_the_staged_successor(self):
        for boundary in ("cache", "predecessor"):
            for failure in ("stop", "prefix"):
                with self.subTest(boundary=boundary, failure=failure):
                    frame = self.frame()
                    request = self.request(frame)
                    stop = InterruptedError("exact staged handoff retirement Stop")
                    requested, acknowledged = threading.Event(), []

                    def stopped():
                        if requested.is_set(): raise stop
                        return False

                    with frame.activate():
                        round_ = W.StandardReadoutRound(request, (7,), stopped)
                        self.rounds.append(round_)
                        logits, cache, state = round_.deliver(torch.tensor([[1, 3]], dtype=torch.long))
                        self.caches.append(cache)
                        G.commit_generation_result(state)
                        generator = torch.Generator().manual_seed(17)
                        self.assertEqual(int(self.sample(logits, generator)[0].item()), 7)
                        rng, global_rng = generator.get_state().clone(), torch.get_rng_state().clone()
                        parent = frame.state_for(self.decoder)
                        prior = parent[G.ACTIVITY_FIELD]
                        stage = round_.stages[1]
                        child = stage.request.invocation.state_for(self.decoder)
                        activity, trial = child[G.ACTIVITY_FIELD], stage.row.trial
                        lease = (stage.cache_fork.leases[-1] if boundary == "cache"
                            else prior.source._custody.lease)
                        release = lease.release
                        prefix = torch.tensor([[1, 3, 7]], dtype=torch.long)
                        version = prefix._version

                        def acknowledge():
                            release()
                            acknowledged.append(lease)
                            if failure == "stop": requested.set()
                            else:
                                prefix.numpy()[0, -1] = 6
                                self.assertEqual(prefix._version, version)

                        with patch.object(lease, "release", side_effect=acknowledge):
                            with self.assertRaises(InterruptedError if failure == "stop" else ValueError) as caught:
                                self.caches.append(round_.deliver(prefix)[1])
                        if failure == "stop": self.assertIs(caught.exception, stop)
                        self.assertIs(caught.exception.staged_retirement_owner, round_)
                        self.assertEqual(acknowledged, [lease])
                        self.assertIs(parent[G.ACTIVITY_FIELD], prior)
                        self.assertIs(child[G.ACTIVITY_FIELD], activity)
                        self.assertEqual(prior.closed, boundary == "predecessor")
                        self.assertEqual(round_.retired, [prior] if prior.closed else [])
                        self.assertEqual(round_.next, 1)
                        self.assertFalse(stage.delivered or trial.committed)
                        with self.assertRaisesRegex(ValueError, "original caller boundary"):
                            round_.deliver(prefix)
                        round_.close()
                        self.assertTrue(round_.closed and activity.closed and trial.closed)
                        self.assertFalse(trial.committed)
                        self.assertNotIn(G.ACTIVITY_FIELD, child)
                        if prior.closed: self.assertNotIn(G.ACTIVITY_FIELD, parent)
                        else: self.assertIs(parent[G.ACTIVITY_FIELD], prior)
                        self.assertTrue(torch.equal(generator.get_state(), rng))
                        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    @torch.no_grad()
    def test_changed_source_or_stop_discards_tail_without_selecting_it(self):
        frame = self.frame(); request = self.request(frame)
        stopped = [False]
        with frame.activate():
            round = W.StandardReadoutRound(request, (7,), lambda: stopped[0]); self.rounds.append(round)
            _logits, cache, state = round.deliver(torch.tensor([[1, 3]], dtype=torch.long)); self.caches.append(cache)
            G.commit_generation_result(state)
            original = G.invocation_activity(self.decoder)
            root = original.history._root
            stopped[0] = True
            with self.assertRaisesRegex(InterruptedError, "stopped before delivery"):
                round.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long))
            stopped[0] = False
            self.decoder.language_head.fill_ternary_(1)
            with self.assertRaisesRegex(ValueError, "actual prefix"):
                round.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long))
            self.assertIs(original.history._root, root)
            self.assertFalse(round.stages[1].row.trial.committed)
            round.close()
            self.assertIs(G.invocation_activity(self.decoder), original)

    @torch.no_grad()
    def test_changed_original_numerical_control_declines_tail_without_adoption(self):
        frame = self.frame(); request = self.request(frame)
        with frame.activate():
            round = W.StandardReadoutRound(request, (7,), lambda: False); self.rounds.append(round)
            _logits, cache, state = round.deliver(torch.tensor([[1, 3]], dtype=torch.long)); self.caches.append(cache)
            G.commit_generation_result(state)
            original = G.invocation_activity(self.decoder)
            self.decoder.final_norm.eps *= 10
            with self.assertRaisesRegex(ValueError, "actual prefix"):
                round.deliver(torch.tensor([[1, 3, 7]], dtype=torch.long))
            self.assertIs(G.invocation_activity(self.decoder), original)
            self.assertFalse(round.stages[1].row.trial.committed)


if __name__ == "__main__": unittest.main()
