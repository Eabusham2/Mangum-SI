"""Real native role operators, accepted events and delayed receiving losses."""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import UltraTorchCortexTests as _Fixture, PACKAGE, X, T, torch, activity


Q = importlib.import_module(PACKAGE + ".ultra_torch_coordination")
N = importlib.import_module(PACKAGE + ".model")
G = importlib.import_module(PACKAGE + ".ultra_native_cortical_learning")
A = importlib.import_module(PACKAGE + ".acceleration")


class UltraTorchCoordinationTests(unittest.TestCase):
    setUp = _Fixture.setUp
    cleanup = _Fixture.cleanup
    sequence = _Fixture.sequence
    _source_region = _Fixture.region

    def region(self, identity="native:coordinator", *, width=1, paged=False, workers=1, best_pick=False):
        result = self._source_region(identity, width=width, paged=paged, best_pick=best_pick)
        result.coordination_enabled, result.coordination_workers = True, workers
        return result

    def codes(self, region, role, **values):
        state = region.control_owner.get_extra_state()
        for name, value in values.items():
            state["codes"][role][name] = bytes((value & 255,)) * region.width
        region.control_owner.set_extra_state(state)

    def step(self, region, cursor, value, **options):
        result = region.step(cursor, value, token_index=cursor.next_index, **options)
        self.results.append(result)
        return result

    def test_native_factory_enables_real_same_owner_coordination_not_reference_models(self):
        B = importlib.import_module(PACKAGE + ".ultra_native_construction")
        backend = B.UltraNativeConstruction("native:coordinator-factory", resources=self.ledger.hooks())
        self.addCleanup(backend.close)
        result = backend.build(lambda: backend.construct_cortical_region(1))
        self.addCleanup(result.close)
        region = result.module
        self.assertTrue(region.coordination_enabled)
        self.assertEqual(len(result.owners), 36)
        self.assertEqual(len(result.cortical_regions), 1)
        self.assertEqual(len(region.control_owner.codes["I"]), 20)
        self.assertFalse(tuple(region.parameters()))
        self.sequence(region, torch.tensor([[[.2], [.3]]], dtype=torch.float64))

    def test_closed_role_really_skips_its_six_projections_and_cell_without_losing_inputs(self):
        region = self.region()
        self.codes(region, "I", gate_bias=-26)
        cursor = region.new_cursor("native:closed", 1, dtype=torch.float64)
        called, original = [], X._UltraLinearAutograd.apply
        def record(values, trigger, owner, *options):
            called.append(owner.owner_id)
            return original(values, trigger, owner, *options)
        with patch.object(X._UltraLinearAutograd, "apply", side_effect=record), torch.no_grad():
            self.step(region, cursor, torch.tensor([[.4]], dtype=torch.float64))
        self.assertEqual(len(called), 30)
        self.assertFalse(any(name.endswith(">I") for name in called))
        self.assertEqual(cursor._coordination.deliveries["I"], (0,))
        self.assertEqual(len(cursor._coordination.frames), 1)
        self.assertEqual(cursor._coordination.frames[0].remaining["I"].item(), 1.)
        self.codes(region, "I", gate_bias=26)
        self.step(region, cursor, torch.tensor([[.5]], dtype=torch.float64))
        self.assertEqual(cursor._coordination.deliveries["I"], (2,))
        self.assertFalse(cursor._coordination.frames)

    def test_pattern_dependent_gates_overlap_without_fixed_top_k_and_rows_are_independent(self):
        region = self.region()
        self.codes(region, "I", gate_bias=-20, gate_input=26)
        self.codes(region, "II", gate_bias=-20, gate_input=-26)
        cursor = region.new_cursor("native:patterns", 2, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[-1.], [1.]], dtype=torch.float64))
        self.assertEqual(cursor._coordination.deliveries["I"], (0, 1))
        self.assertEqual(cursor._coordination.deliveries["II"], (1, 0))
        self.assertEqual(cursor._coordination.deliveries["IV"], (1, 1))
        # The two pending examples are exact source portions, not fabricated
        # whole-frame duplicates or a top-k selected expert list.
        self.assertEqual(len(cursor._coordination.frames), 1)
        torch.testing.assert_close(cursor._coordination.frames[0].remaining["I"], torch.tensor([[1.], [0.]], dtype=torch.float64))

    def test_learned_delay_fraction_is_received_once_and_keeps_source_identity(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)  # Actual1.5 logical units.
        cursor = region.new_cursor("native:delay", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.4]], dtype=torch.float64))
        self.assertEqual(cursor._coordination.deliveries["IV"], (0,))
        self.assertEqual(cursor.states["IV"]["activity"].item(), 0.)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        first = cursor._coordination.frames[0]
        self.assertEqual(first.ordinal, 0)
        self.assertEqual(first.remaining["IV"].item(), .5)
        self.assertEqual(first.due["IV"].item(), 2.5)
        self.step(region, cursor, torch.tensor([[.1]], dtype=torch.float64))
        self.assertEqual(cursor._coordination.deliveries["IV"], (1,))
        self.assertTrue(all(frame.ordinal != 0 for frame in cursor._coordination.frames))
        digest, before = cursor.coordination_digest(), dict(self.ledger.held)
        duplicate = region.step(cursor, torch.tensor([[.1]], dtype=torch.float64), token_index=2)
        self.results.append(duplicate)
        self.assertEqual(cursor.coordination_digest(), digest)
        self.assertEqual(self.ledger.held, before)

    def test_exact_causal_input_derivatives_include_native_delayed_source_events(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        self.codes(region, "I", gate_bias=0, gate_input=3)
        value = torch.tensor([[[.13], [.17], [-.21], [.16], [.23]]], dtype=torch.float64, requires_grad=True)
        def function(inputs):
            return self.sequence(region, inputs).output
        self.assertTrue(torch.autograd.gradcheck(function, (value,), eps=1e-6, atol=2e-6, rtol=3e-4))
        output = self.sequence(region, value).output
        gradient, = torch.autograd.grad(output[:, -1].sum(), value)
        self.assertNotEqual(gradient[0, 0].item(), 0.)

    def test_real_native_learning_credits_delay_and_gate_controls_in_the_same_transaction(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23, gate_bias=0, gate_input=3)
        before = region.control_owner.get_extra_state()
        values = torch.tensor([[[.3], [.4], [.2], [.1], [.5]]], dtype=torch.float64)
        with N.packed_online_step((region,), max_scratch_synapses=100):
            wave = G.current_cortical_learning(region)
            output = self.sequence(region, values, learning=wave).output
            output[:, -1].sum().backward()
            for name in ("gate_bias", "gate_input", "transmission_delay"):
                self.assertIn(("IV", name), wave.seen)
                row = X.CORTICAL_ROLES.index("IV") * len(X.CONTROL_NAMES) + X.CONTROL_NAMES.index(name)
                self.assertNotEqual(wave.gradients[row, 0].item(), 0.)
            self.assertEqual(region.control_owner.get_extra_state(), before)
        self.assertEqual(region.control_owner.revision, before["revision"] + 1)
        self.assertNotEqual(region.control_owner.get_extra_state()["remainders"]["IV"], before["remainders"]["IV"])

    def test_pending_queue_fork_adopt_core_snapshot_and_tensor_capsule_roundtrip(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        cursor = region.new_cursor("native:pending-roundtrip", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        digest = cursor.coordination_digest()
        child = cursor.fork()
        self.assertEqual(child.coordination_digest(), digest)
        captured = cursor.snapshot(learned_binding="a" * 64)
        self.addCleanup(captured.close)
        restored = region.restore_cursor(captured.state, learned_binding="a" * 64)
        self.assertEqual(restored.coordination_digest(), digest)
        self.step(region, child, torch.tensor([[.3]], dtype=torch.float64))
        self.assertEqual(cursor.coordination_digest(), digest)
        cursor.adopt(child)
        self.step(region, restored, torch.tensor([[.3]], dtype=torch.float64))
        self.assertEqual(restored.coordination_digest(), cursor.coordination_digest())
        invalid = copy.deepcopy(captured.state)
        invalid["coordination"]["deliveries"]["IV"] = (1,)
        with self.assertRaises(ValueError): region.restore_cursor(invalid, learned_binding="a" * 64)

    def test_actual_cached_full_and_portable_generation_keep_the_same_event_frontier(self):
        Z = importlib.import_module("tests.engine.test_ultra_native_cortical_runtime")
        R = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        value = Z.decoder(self, region=region)
        cached, whole = Z.frame(value), Z.frame(value)
        self.addCleanup(cached.close_ultra_activity); self.addCleanup(whole.close_ultra_activity)
        cache = None
        for length in (2, 3, 4):
            tokens = torch.tensor([[4, 8, 12, 16][:length]])
            left, cache, _ = Z.advance(value, cached, tokens, cache=cache)
            right, _, _ = Z.advance(value, whole, tokens, cached=False)
            torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)
        accepted = cached.state_for(value)[R.ACTIVITY_FIELD]
        portable = accepted.portable()
        self.addCleanup(portable.close)
        codec = importlib.import_module(PACKAGE + ".execution_state_codec")
        directory = Path(self.temporary.name).resolve() / "native-event-capsule"
        directory.mkdir()
        writer = codec.ExecutionStateWriter(directory)
        tree = writer.encode(portable)
        reader = codec.ExecutionStateReader(directory, writer.files, pager=None, device="cpu")
        self.addCleanup(reader.close)
        decoded = reader.decode(tree)
        self.addCleanup(decoded.close)
        imported = decoded.bind_verified(value)
        self.addCleanup(imported.close)
        original = accepted.sessions[region.owner_id].cursor
        self.assertEqual(imported.sessions[region.owner_id].cursor.coordination_digest(), original.coordination_digest())
        cache.close()

    def test_source_and_candidate_admission_faults_are_atomic_and_retryable(self):
        region = self.region()
        self.codes(region, "I", gate_bias=-26)
        cursor = region.new_cursor("native:queue-refusal", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.1]], dtype=torch.float64))
        before, held = cursor.coordination_digest(), dict(self.ledger.held)
        for purpose in ("role event queue candidate", "timestamped source activity"):
            self.ledger.deny = purpose
            with self.assertRaises(T.UltraTemporalPause): self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
            self.ledger.deny = None
            self.assertEqual(cursor.coordination_digest(), before)
            self.assertEqual(cursor.next_index, 1)
            self.assertEqual(self.ledger.held, held)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        self.assertEqual(cursor.next_index, 2)

    def test_native_queue_rollback_restores_pending_sources_and_control_history(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        cursor = region.new_cursor("native:transaction-rollback", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        digest, controls = cursor.coordination_digest(), region.control_owner.get_extra_state()
        with self.assertRaisesRegex(RuntimeError, "late receiving outcome"):
            with N.packed_online_step((region,), max_scratch_synapses=100):
                result = self.sequence(region, torch.tensor([[[.3], [.2], [.1]]], dtype=torch.float64), cursor=cursor,
                    learning=G.current_cortical_learning(region))
                result.output.sum().backward()
                raise RuntimeError("late receiving outcome refused")
        self.assertEqual(cursor.coordination_digest(), digest)
        self.assertEqual(region.control_owner.get_extra_state(), controls)
        self.assertEqual(cursor.next_index, 1)

    def test_independent_role_workers_really_overlap_and_budget_fallback_keeps_selected_work(self):
        region = self.region(workers=2)
        barrier = threading.Barrier(2)
        original = X._cell
        threads, lock = set(), threading.Lock()
        def cell(*arguments, **keywords):
            with lock: threads.add(threading.get_ident())
            barrier.wait(timeout=5)
            return original(*arguments, **keywords)
        with patch.object(X, "_cell", cell), torch.no_grad():
            parallel = self.sequence(region, torch.tensor([[[.2]]], dtype=torch.float64))
        self.assertEqual(len(threads), 2)
        self.assertEqual(parallel.cursor._coordination.concurrency, 2)
        self.ledger.deny = "concurrent native role workers"
        with torch.no_grad(): serial = self.sequence(region, torch.tensor([[[.2]]], dtype=torch.float64))
        self.ledger.deny = None
        self.assertEqual(serial.cursor._coordination.concurrency, 1)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                torch.testing.assert_close(parallel.cursor.states[role][name], serial.cursor.states[role][name], atol=0, rtol=0)
        self.assertEqual(serial.cursor._coordination.deliveries, parallel.cursor._coordination.deliveries)

    def test_acceleration_off_keeps_native_roles_queued_and_computes_bit_identically(self):
        region = self.region(workers=2)
        self.codes(region, "IV", transmission_delay=-23)
        inputs = torch.tensor([[[.2], [.3], [.1]]], dtype=torch.float64)
        with A.acceleration_scope(True), torch.no_grad():
            parallel = self.sequence(region, inputs)
        original, observed = X._cell, []
        def record(*args, **kwargs):
            observed.append((threading.get_ident(), A.acceleration_enabled()))
            return original(*args, **kwargs)
        with A.acceleration_scope(False), torch.no_grad(), patch.object(X, "_cell", record), \
                patch.object(Q, "ThreadPoolExecutor", side_effect=AssertionError("Off must not start role workers")):
            serial = self.sequence(region, inputs)
        self.assertTrue(observed)
        self.assertEqual(set(observed), {(threading.get_ident(), False)})
        self.assertEqual((parallel.cursor._coordination.concurrency, serial.cursor._coordination.concurrency), (2, 1))
        self.assertTrue(torch.equal(parallel.output.view(torch.int64), serial.output.view(torch.int64)))
        self.assertEqual(parallel.cursor.coordination_digest(), serial.cursor.coordination_digest())
        self.assertEqual(region.coordination_workers, 2)

    def test_admission_callbacks_cannot_mutate_close_capture_or_restore_half_staged_activity(self):
        region = self.region()
        cursor = region.new_cursor("native:callback-phase", 1, dtype=torch.float64)
        before = region.control_owner.get_extra_state()
        seen = []
        def callback(purpose):
            if "role event queue candidate" not in purpose:
                return
            for operation in (cursor.close, region.close, lambda: cursor.snapshot(learned_binding="a" * 64),
                    lambda: region.control_owner.set_extra_state(before), cursor.coordination_digest):
                with self.assertRaises(RuntimeError): operation()
                seen.append(operation)
        self.ledger.callback = callback
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        self.ledger.callback = None
        self.assertEqual(len(seen), 5)
        self.assertEqual(cursor.next_index, 1)
        self.assertEqual(region.control_owner.get_extra_state(), before)

    def test_late_target_fault_cannot_publish_a_partial_boundary_or_consume_queued_input(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        cursor = region.new_cursor("native:late-target-failure", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        before, held, original = cursor.coordination_digest(), dict(self.ledger.held), X._cell
        def failed(core, role, *arguments, **keywords):
            if role == "VI": raise ValueError("actual sixth native target refused")
            return original(core, role, *arguments, **keywords)
        with patch.object(X, "_cell", failed):
            with self.assertRaisesRegex(ValueError, "sixth native"):
                self.step(region, cursor, torch.tensor([[.3]], dtype=torch.float64))
        self.assertEqual(cursor.coordination_digest(), before)
        self.assertEqual(cursor.next_index, 1)
        self.assertEqual(self.ledger.held, held)

    def test_retired_source_release_fault_keeps_accepted_state_and_charge_until_explicit_retry(self):
        region = self.region()
        cursor = region.new_cursor("native:source-release-fault", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        before = cursor.coordination_digest()
        self.ledger.release_failure = "timestamped source activity"
        with self.assertRaises(T.UltraTemporalCleanupError):
            self.step(region, cursor, torch.tensor([[.3]], dtype=torch.float64))
        self.ledger.release_failure = None
        self.assertGreater(region.control_owner.pending_retirements, 0)
        region.control_owner.retry_cleanup()
        self.assertEqual(cursor.coordination_digest(), before)
        self.assertEqual(cursor.next_index, 1)
        self.step(region, cursor, torch.tensor([[.3]], dtype=torch.float64))
        self.assertEqual(cursor.next_index, 2)

    def test_postpublication_old_queue_release_fault_keeps_committed_frontier(self):
        region = self.region()
        cursor = region.new_cursor("native:old-root-release-fault", 1, dtype=torch.float64)
        self.step(region, cursor, torch.tensor([[.2]], dtype=torch.float64))
        self.ledger.release_failure = "role event queue candidate"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            self.step(region, cursor, torch.tensor([[.3]], dtype=torch.float64))
        self.assertTrue(raised.exception.committed)
        self.assertEqual(cursor.next_index, 2)
        self.assertEqual(cursor._coordination.deliveries["IV"], (2,))
        self.ledger.release_failure = None
        region.control_owner.retry_cleanup()
        before = cursor.coordination_digest()
        repeated = region.step(cursor, torch.tensor([[.3]], dtype=torch.float64), token_index=1)
        self.results.append(repeated)
        self.assertEqual(cursor.coordination_digest(), before)

    def test_gate_and_delay_control_derivatives_match_the_actual_piecewise_equations(self):
        region = self.region()
        self.codes(region, "IV", gate_bias=0, gate_input=3, transmission_delay=-23)
        inputs = torch.tensor([[[.13], [.17], [-.21], [.16], [.23]]], dtype=torch.float64)
        original = X._ControlTile.forward
        for family in ("gate_bias", "gate_input", "transmission_delay"):
            def evaluate(epsilon):
                def shifted(ctx, trigger, owner, learning, role, name, start, count, dtype, device):
                    value = original(ctx, trigger, owner, learning, role, name, start, count, dtype, device)
                    return value + epsilon if role == "IV" and name == family else value
                with patch.object(X._ControlTile, "forward", shifted):
                    return self.sequence(region, inputs).output[:, -1].sum().item()
            epsilon = 1e-5
            numerical = (evaluate(epsilon) - evaluate(-epsilon)) / (2 * epsilon)
            with region.learning_wave() as wave:
                self.sequence(region, inputs, learning=wave).output[:, -1].sum().backward()
                row = X.CORTICAL_ROLES.index("IV") * len(X.CONTROL_NAMES) + X.CONTROL_NAMES.index(family)
                actual = wave.gradients[row, 0].item()
            self.assertNotEqual(actual, 0.)
            self.assertAlmostEqual(actual, numerical, delta=max(1e-9, abs(numerical) * 2e-4))

    def test_readonly_pending_source_fork_cannot_credit_the_original_active_learning_wave(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        cursor = region.new_cursor("native:readonly-pending-learning", 1, dtype=torch.float64)
        original_input = torch.tensor([[.2]], dtype=torch.float64, requires_grad=True)
        with region.learning_wave() as wave:
            self.step(region, cursor, original_input, learning=wave)
            fork = cursor.fork()
            future = torch.tensor([[[.3], [.2], [.1]]], dtype=torch.float64, requires_grad=True)
            self.sequence(region, future, cursor=fork, learning=None).output.sum().backward()
            self.assertFalse(wave.seen)
            self.assertTrue(all(entry.calls == 0 for entry in wave.inner.entries))
            self.assertIsNone(original_input.grad)

    def test_paged_authorities_and_derivative_grid_use_same_native_event_path(self):
        region = self.region(paged=True)
        self.codes(region, "IV", transmission_delay=-23)
        inputs = torch.tensor([[[.1], [.2], [.3], [.2]]], dtype=torch.float64)
        with N.packed_online_step((region,), max_scratch_synapses=100):
            wave = G.current_cortical_learning(region)
            self.assertNotIsInstance(wave.gradients, torch.Tensor)
            self.sequence(region, inputs, learning=wave).output.sum().backward()
        self.assertTrue(all(owner.activity_state_format == "paged-integer-v3" for owner in region.projection_owners))
        self.assertTrue(all(owner.paged_state_pool is self.pool for owner in region.projection_owners))

    def test_padded_example_retains_only_its_actual_events_and_matches_independent_execution(self):
        region = self.region()
        self.codes(region, "IV", transmission_delay=-23)
        inputs = torch.tensor([[[.2], [7.], [8.]], [[.1], [.3], [.2]]], dtype=torch.float64)
        mask = torch.tensor([[True, False, False], [True, True, True]])
        batch = self.sequence(region, inputs, attention_mask=mask)
        alone = self.sequence(region, inputs[:1, :1])
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                torch.testing.assert_close(batch.cursor.states[role][name][:1], alone.cursor.states[role][name], atol=0, rtol=0)
        self.assertEqual(batch.cursor.steps, (1, 3))
        self.assertEqual(batch.cursor._coordination.time[0].item(), 1.)
        self.assertEqual(batch.cursor._coordination.deliveries["IV"][0], 0)


del _Fixture

if __name__ == "__main__": unittest.main()
