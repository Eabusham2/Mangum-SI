"""Tiny actual six-role CPU operators; no decoder, brain, corpus or training run."""
from __future__ import annotations

import copy
import gc
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_tensor_cortex_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
X = importlib.import_module(PACKAGE + ".ultra_torch_cortex")
U = importlib.import_module(PACKAGE + ".ultra_torch")
C = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
R = importlib.import_module(PACKAGE + ".ultra_cortex")
T = importlib.import_module(PACKAGE + ".ultra_temporal")


class Ledger:
    def __init__(self):
        self.held, self.calls, self.serial = {}, [], 0
        self.deny, self.callback, self.release_failure = None, None, None

    def reserve(self, size, purpose):
        self.calls.append((size, purpose))
        if self.callback is not None:
            self.callback(purpose)
        if self.deny is not None and self.deny in purpose:
            return None
        self.serial += 1
        self.held[self.serial] = (size, purpose)
        return self.serial

    def release(self, token):
        if token not in self.held:
            raise AssertionError("cortical resource charge retired twice")
        if self.release_failure is not None and self.release_failure in self.held[token][1]:
            raise RuntimeError("injected failure-atomic cortical release refusal")
        del self.held[token]

    def hooks(self):
        return T.ResourceHooks(self.reserve, self.release)


def activity(cursor):
    return {role: {name: value.detach().clone() for name, value in state.items()}
            for role, state in cursor.states.items()}


class UltraTorchCortexTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-tensor-cortex-")
        self.addCleanup(self.temporary.cleanup)
        self.ledger = Ledger()
        self.pool = P.UltraPagePool(Path(self.temporary.name).resolve() / "pages", "cortex:pool",
            page_bytes=32, cache_bytes=96, batch_pages=8, resources=self.ledger.hooks())
        self.owners, self.regions, self.readers, self.results = [], [], [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.callback = self.ledger.release_failure = None
        for result in self.results:
            result.close()
        self.results.clear()
        for region in self.regions:
            region.close()
        for owner in self.owners:
            owner.close()
        for reader in self.readers:
            reader.close()
        self.regions.clear()
        self.owners.clear()
        self.readers.clear()
        gc.collect()
        self.pool.retry_cleanup()
        self.pool.close()
        self.assertFalse(self.ledger.held)

    def region(self, identity="cortex:region", *, width=2, paged=False, best_pick=False):
        projections = {}
        for source in X.CORTICAL_ROLES:
            for target in X.CORTICAL_ROLES:
                matrix = C.UltraConnectionMatrix.from_values(width, width,
                    [1] * (width * width), [1] * (width * width))
                if paged:
                    matrix = P.UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
                    self.readers.append(matrix)
                owner = U.UltraTorchMatrixOwner(identity + ":" + source + ">" + target,
                    matrix, scale=.15, learning_rate=1, resources=self.ledger.hooks(),
                    paged_state_pool=self.pool if paged else None)
                self.owners.append(owner)
                projections[source, target] = owner
        region = X.UltraTorchCorticalRegion(identity, projections, resources=self.ledger.hooks(),
            seed=7, best_pick_enabled=best_pick)
        self.regions.append(region)
        return region

    def sequence(self, region, inputs, **options):
        result = region.sequence(inputs, **options)
        self.results.append(result)
        return result

    def test_actual_36_owners_and_compact_control_registry_have_no_float_master(self):
        region = self.region()
        self.assertEqual(len(region.projection_owners), 36)
        self.assertEqual(tuple(region.__dict__[X.OWNER_REGISTRY]), region.projection_owners)
        self.assertEqual(region.__dict__[X.CORTICAL_REGISTRY], (region.control_owner,))
        self.assertTrue(region.control_owner._ultra_cortical_authority)
        inventory = region.inventory()
        self.assertEqual(inventory["controlOwner"]["controlCodeBytes"], 6 * len(X.CONTROL_NAMES) * 2)
        self.assertEqual(inventory["controlOwner"]["controlRemainderBytes"], 6 * len(X.CONTROL_NAMES) * 2 * 2)
        self.assertFalse(tuple(region.parameters()))
        self.assertFalse(inventory["nativeModelIntegrationComplete"])

    def test_tensor_roles_match_actual_reference_cell_forward_without_reference_reconstruction(self):
        region = self.region()
        reference = R.UltraCorticalRegion("cortex:oracle", 2, seed=7)
        # The tiny dense oracle uses the identical packed operators, including
        # physical scaling, not a separately learned model.
        reference.connections = {key: owner.matrix for key, owner in
            (((s, t), region.projections[s + "_" + t].owner) for s in X.CORTICAL_ROLES for t in X.CORTICAL_ROLES)}
        reference_executor = reference._executor
        class PhysicalScale:
            @staticmethod
            def forward(matrix, batch):
                return [[.15 * item for item in row] for row in reference_executor.forward(matrix, batch)]
            @staticmethod
            def status():
                return reference_executor.status()
        reference._executor = PhysicalScale()
        cursor = region.new_cursor("cortex:reference-run", 1, dtype=torch.float64)
        inputs = torch.tensor([[[.1, -.2], [.2, .3], [-.1, .2], [.3, .1]]], dtype=torch.float64)
        for index in range(inputs.shape[1]):
            result = region.step(cursor, inputs[:, index], token_index=index)
            self.results.append(result)
            expected = reference.advance(inputs[0, index].tolist())
            for role, wanted in zip(X.CORTICAL_ROLES, expected.roles):
                torch.testing.assert_close(cursor.states[role]["activity"][0], torch.tensor(wanted, dtype=torch.float64), atol=2e-7, rtol=2e-6)
        # The reference is only an oracle in this test; production construction
        # uses the provided36 authorities and never allocates its matrices.

    def test_batch_rows_and_future_tokens_cannot_change_an_earlier_output(self):
        region = self.region()
        inputs = torch.tensor([[[.1, .2], [.3, .4], [.2, -.1]], [[-.3, .5], [.2, .4], [.1, .7]]], dtype=torch.float64)
        together = self.sequence(region, inputs).output
        for row in range(2):
            independent = self.sequence(region, inputs[row:row + 1]).output
            torch.testing.assert_close(together[row:row + 1], independent, atol=0, rtol=0)
        changed = inputs.clone()
        changed[:, 2] = 7
        other = self.sequence(region, changed).output
        torch.testing.assert_close(together[:, :2], other[:, :2], atol=0, rtol=0)

    def test_right_padding_never_advances_inactive_example_or_exposes_output(self):
        region = self.region()
        inputs = torch.tensor([[[.1, .2], [8., -8.], [8., 8.]], [[.2, -.1], [.2, .3], [.1, .2]]], dtype=torch.float64)
        mask = torch.tensor([[True, False, False], [True, True, True]])
        result = self.sequence(region, inputs, attention_mask=mask)
        independent = self.sequence(region, inputs[:1, :1])
        self.assertEqual(result.cursor.steps, (1, 3))
        self.assertTrue(torch.equal(result.output[0, 1:], torch.zeros((2, 2), dtype=torch.float64)))
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                torch.testing.assert_close(result.cursor.states[role][name][0], independent.cursor.states[role][name][0], atol=0, rtol=0)

    def test_exact_input_adjoint_through_multiple_recurrent_boundaries(self):
        region = self.region(width=1)
        def function(value):
            return self.sequence(region, value).output
        values = torch.tensor([[[.13], [.17], [-.21]]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(function, (values,), eps=1e-6, atol=2e-6, rtol=3e-4))

    def test_ordinary_processing_never_reads_or_updates_dendritic_compartments(self):
        region = self.region(best_pick=True)
        inputs = torch.ones((1, 3, 2), dtype=torch.float64) * .2
        result = self.sequence(region, inputs)
        for role in X.CORTICAL_ROLES:
            self.assertTrue(torch.equal(result.cursor.states[role]["branch0"], torch.zeros((1, 2), dtype=torch.float64)))
        with self.assertRaises(ValueError):
            self.sequence(region, inputs, best_pick=True)
        scoped_cursor = region.new_cursor("cortex:search", 1, dtype=torch.float64)
        with region.best_pick_scope("cortex:search", "candidate:0") as scope:
            branch = self.sequence(region, inputs, cursor=scoped_cursor, best_pick=scope)
        self.assertTrue(bool((branch.cursor.states["I"]["branch0"] != 0).any().item()))
        for role in X.CORTICAL_ROLES[1:]:
            self.assertTrue(torch.equal(branch.cursor.states[role]["branch0"], torch.zeros((1, 2), dtype=torch.float64)))
        with self.assertRaises(ValueError):
            region.step(scoped_cursor, inputs[:, 0], token_index=3, best_pick=scope)

    def test_actual_learning_wave_updates_compact_controls_and_packed_authority_once(self):
        region = self.region(width=1)
        before = region.control_owner.get_extra_state()
        with region.learning_wave() as wave:
            result = self.sequence(region, torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64), learning=wave)
            (result.output.sum() * 100).backward()
            self.assertEqual(region.control_owner.get_extra_state(), before)
            self.assertTrue(all(owner.revision == 0 for owner in region.projection_owners))
        after = region.control_owner.get_extra_state()
        self.assertEqual(after["revision"], 1)
        self.assertNotEqual(after["remainders"], before["remainders"])
        self.assertTrue(any(owner.revision == 1 for owner in region.projection_owners))
        self.assertIsNone(region._active_wave)

    def test_full_control_gradient_matches_numerical_perturbation_of_normalized_code(self):
        region = self.region(width=1)
        inputs = torch.tensor([[[.13], [.17], [-.21], [.19]]], dtype=torch.float64)
        forward = X._ControlTile.forward
        role, family = "IV", "integration_tau"
        def trial(perturbation):
            def shifted(ctx, trigger, owner, learning, observed_role, name, start, count, dtype, device):
                value = forward(ctx, trigger, owner, learning, observed_role, name, start, count, dtype, device)
                return value + perturbation if (observed_role, name, start) == (role, family, 0) else value
            with patch.object(X._ControlTile, "forward", shifted):
                return float(self.sequence(region, inputs).output.sum().item())
        epsilon = 1e-5
        numerical = (trial(epsilon) - trial(-epsilon)) / (2 * epsilon)
        with region.learning_wave() as wave:
            self.sequence(region, inputs, learning=wave).output.sum().backward()
            index = X.CORTICAL_ROLES.index(role) * len(X.CONTROL_NAMES) + X.CONTROL_NAMES.index(family)
            actual = float(wave.gradients[index, 0])
        self.assertNotEqual(actual, 0.)
        self.assertAlmostEqual(actual, numerical, delta=max(1e-8, abs(numerical) * 2e-4))

    def test_learned_stream_is_bounded_and_excludes_remainders_and_operational_state(self):
        region = self.region()
        owner = region.control_owner
        original = list(owner.iter_learned_chunks(chunk_bytes=64))
        self.assertTrue(all(type(value) is bytes and 0 < len(value) <= 64 for value in original))
        state = owner.get_extra_state()
        state["remainders"]["I"]["threshold"] = b"\x01\x00" * 2
        state["learning_rate"] = .8
        owner.set_extra_state(state)
        self.assertEqual(list(owner.iter_learned_chunks(chunk_bytes=64)), original)
        state["codes"]["I"]["threshold"] = b"\x00" * 2
        owner.set_extra_state(state)
        self.assertNotEqual(list(owner.iter_learned_chunks(chunk_bytes=64)), original)
        with owner.learned_read(chunk_bytes=64) as capability:
            with self.assertRaisesRegex(RuntimeError, "reenter"):
                owner.close()
            with self.assertRaises(RuntimeError):
                list(owner._iter_learned_chunks(capability=object(), chunk_bytes=64))
            self.assertTrue(list(owner._iter_learned_chunks(capability=capability, chunk_bytes=64)))

    def test_wave_body_failure_restores_cursor_and_all_compact_authority(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:rollback", 1, dtype=torch.float64)
        before = region.control_owner.get_extra_state()
        owners = tuple(owner.get_extra_state() for owner in region.projection_owners)
        with self.assertRaisesRegex(RuntimeError, "late batch"):
            with region.learning_wave() as wave:
                result = self.sequence(region, torch.ones((1, 3, 1), dtype=torch.float64), cursor=cursor, learning=wave)
                result.output.sum().backward()
                raise RuntimeError("late batch refusal")
        self.assertEqual(cursor.next_index, 0)
        self.assertEqual(cursor.steps, (0,))
        self.assertEqual(region.control_owner.get_extra_state(), before)
        self.assertEqual(tuple(owner.get_extra_state() for owner in region.projection_owners), owners)

    def test_full_tape_refusal_precedes_any_token_and_control_publication(self):
        region = self.region()
        cursor = region.new_cursor("cortex:pressure", 1, dtype=torch.float64)
        before = activity(cursor)
        self.ledger.deny = "complete cortical trajectory tape"
        with self.assertRaises(T.UltraTemporalPause):
            region.sequence(torch.ones((1, 4, 2), dtype=torch.float64), cursor=cursor)
        self.ledger.deny = None
        self.assertEqual(cursor.next_index, 0)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                self.assertTrue(torch.equal(before[role][name], cursor.states[role][name]))

    def test_latest_retry_is_identical_without_new_tape_or_neural_advance(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:retry", 1, dtype=torch.float64)
        inputs = torch.tensor([[.2]], dtype=torch.float64)
        first = region.step(cursor, inputs, token_index=0)
        self.results.append(first)
        before = activity(cursor)
        self.ledger.deny = "complete cortical trajectory tape"
        duplicate = region.step(cursor, inputs, token_index=0)
        self.results.append(duplicate)
        self.ledger.deny = None
        self.assertIs(first.output, duplicate.output)
        self.assertEqual(cursor.next_index, 1)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                self.assertTrue(torch.equal(before[role][name], cursor.states[role][name]))
        with self.assertRaises(ValueError):
            region.step(cursor, inputs + .1, token_index=0)
        with self.assertRaises(ValueError):
            region.step(cursor, inputs, token_index=3)

    def test_private_fork_changes_only_selected_cursor_and_adoption_rejects_stale_children(self):
        region = self.region(width=1, best_pick=True)
        parent = region.new_cursor("cortex:branch", 1, dtype=torch.float64)
        self.results.append(region.step(parent, torch.tensor([[.2]], dtype=torch.float64), token_index=0))
        chosen, rejected = parent.fork(), parent.fork()
        origin = activity(parent)
        with region.best_pick_scope(parent.invocation_id, "candidate:a") as scope:
            self.results.append(region.step(chosen, torch.tensor([[.4]], dtype=torch.float64),
                token_index=1, best_pick=scope))
        self.results.append(region.step(rejected, torch.tensor([[-.8]], dtype=torch.float64), token_index=1))
        self.assertEqual(parent.next_index, 1)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                self.assertTrue(torch.equal(origin[role][name], parent.states[role][name]))
        wanted = activity(chosen)
        parent.adopt(chosen)
        self.assertTrue(chosen._closed)
        self.assertEqual(parent.next_index, 2)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                self.assertTrue(torch.equal(wanted[role][name], parent.states[role][name]))
        with self.assertRaises(ValueError):
            parent.adopt(rejected)

    def test_closed_cursor_wire_restores_exact_next_step_and_validates_binding(self):
        region = self.region(width=1)
        result = self.sequence(region, torch.tensor([[[.2], [.3]]], dtype=torch.float64))
        cursor = result.cursor
        with cursor.snapshot(learned_binding="a" * 64) as state:
            restored = region.restore_cursor(state, learned_binding="a" * 64)
            with self.assertRaises(ValueError):
                region.restore_cursor(state, learned_binding="b" * 64)
            malformed = copy.deepcopy(state)
            malformed["states"]["V"]["activity"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                region.restore_cursor(malformed, learned_binding="a" * 64)
        for current in (cursor, restored):
            self.results.append(region.step(current, torch.tensor([[.17]], dtype=torch.float64), token_index=2))
        self.assertEqual(cursor.steps, restored.steps)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                torch.testing.assert_close(cursor.states[role][name], restored.states[role][name], atol=0, rtol=0)

    def test_actual_paged_projections_control_derivatives_and_cursor_learning_have_no_resident_matrix_fallback(self):
        region = self.region("cortex:paged", width=1, paged=True)
        with patch.object(U.UltraTorchMatrixOwner, "_credit_candidate", side_effect=AssertionError("resident vector fallback")):
            with region.learning_wave() as wave:
                result = self.sequence(region, torch.tensor([[[.2], [.3], [.1]]], dtype=torch.float64), learning=wave)
                (result.output.sum() * 50).backward()
                self.assertNotIsInstance(wave.gradients, torch.Tensor)
        self.assertEqual(region.control_owner.revision, 1)
        self.assertTrue(all(owner.activity_state_format == "paged-integer-v3" for owner in region.projection_owners))
        self.assertLessEqual(self.pool.cached_bytes, self.pool.cache_bytes)

    def test_caught_invalid_gradient_poisoning_rolls_back_the_entire_wave(self):
        region = self.region(width=1)
        before = region.control_owner.get_extra_state()
        with self.assertRaises(RuntimeError):
            with region.learning_wave() as wave:
                result = self.sequence(region, torch.tensor([[[.2], [.3]]], dtype=torch.float64), learning=wave)
                result.output.sum().backward()
                with self.assertRaises(ValueError):
                    wave.control_gradient("I", "threshold", 0, torch.tensor([float("nan")]))
        self.assertIsNone(region._active_wave)
        self.assertEqual(region.control_owner.get_extra_state(), before)
        self.assertTrue(all(owner.revision == 0 for owner in region.projection_owners))

    def test_tape_callbacks_cannot_close_restore_or_finish_an_active_trajectory(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:reentry", 1, dtype=torch.float64)
        state = region.control_owner.get_extra_state()
        attempted = []
        with region.learning_wave() as wave:
            def callback(label):
                if "complete cortical trajectory tape" not in label:
                    return
                self.ledger.callback = None
                for action in (cursor.close, region.close, lambda: region.control_owner.set_extra_state(state), wave.commit, wave.discard):
                    with self.assertRaises(RuntimeError):
                        action()
                    attempted.append(action)
            self.ledger.callback = callback
            self.sequence(region, torch.tensor([[[.2], [.3]]], dtype=torch.float64),
                cursor=cursor, learning=wave).output.sum().backward()
        self.assertEqual(len(attempted), 5)
        self.assertFalse(region._closing)
        self.assertEqual(cursor.next_index, 2)

    def test_unreturned_cursor_is_explicitly_closed_when_whole_tape_is_refused(self):
        region = self.region(width=1)
        before = dict(self.ledger.held)
        self.ledger.deny = "complete cortical trajectory tape"
        caught = None
        try:
            region.sequence(torch.ones((1, 2, 1), dtype=torch.float64))
        except BaseException as error:
            caught = error  # Retain the real traceback intentionally.
        self.ledger.deny = None
        self.assertIsInstance(caught, T.UltraTemporalPause)
        self.assertEqual(self.ledger.held, before)

    def test_late_projection_commit_refusal_restores_all_controls_and_cursors(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:commit-refusal", 1, dtype=torch.float64)
        before = region.control_owner.get_extra_state()
        with self.assertRaises(T.UltraTemporalPause):
            with region.learning_wave() as wave:
                self.sequence(region, torch.tensor([[[.3], [.2], [.4]]], dtype=torch.float64),
                    cursor=cursor, learning=wave).output.sum().backward()
                self.ledger.deny = "atomic tensor-to-discrete local credit"
        self.ledger.deny = None
        self.assertEqual(region.control_owner.get_extra_state(), before)
        self.assertEqual(cursor.next_index, 0)
        self.assertTrue(all(owner.revision == 0 for owner in region.projection_owners))

    def test_best_pick_control_learning_leaves_every_unused_branch_family_unchanged(self):
        region = self.region(width=1, best_pick=True)
        cursor = region.new_cursor("cortex:learned-branch", 1, dtype=torch.float64)
        before = region.control_owner.get_extra_state()
        with region.learning_wave() as wave, region.best_pick_scope(cursor.invocation_id, "candidate:0") as scope:
            self.sequence(region, torch.tensor([[[.2], [.3], [.4]]], dtype=torch.float64), cursor=cursor,
                feedback=torch.ones((1, 3, 1), dtype=torch.float64) * .2,
                best_pick=scope, learning=wave).output.sum().backward()
        after = region.control_owner.get_extra_state()
        for role in X.CORTICAL_ROLES[1:]:
            for name in X.CONTROL_NAMES:
                if name.startswith("branch"):
                    self.assertEqual(after["codes"][role][name], before["codes"][role][name])
                    self.assertEqual(after["remainders"][role][name], before["remainders"][role][name])

    def test_control_derivative_cleanup_refusal_rolls_back_and_keeps_retryable_charge(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:cleanup-rollback", 1, dtype=torch.float64)
        before = region.control_owner.get_extra_state()
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            with region.learning_wave() as wave:
                self.sequence(region, torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64),
                    cursor=cursor, learning=wave).output.sum().backward()
                self.ledger.release_failure = "transient loss-control derivatives"
        self.assertFalse(raised.exception.committed)
        self.assertEqual(cursor.next_index, 0)
        self.assertEqual(region.control_owner.get_extra_state(), before)
        self.assertGreater(region.control_owner.pending_retirements, 0)
        self.assertTrue(all(owner.revision == 0 for owner in region.projection_owners))
        self.ledger.release_failure = None
        region.control_owner.retry_cleanup()
        self.assertEqual(region.control_owner.pending_retirements, 0)

    def test_postcommit_old_control_retirement_failure_keeps_whole_wave_committed(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:committed-cleanup", 1, dtype=torch.float64)
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            with region.learning_wave() as wave:
                self.sequence(region, torch.tensor([[[.3], [.4], [.2]]], dtype=torch.float64),
                    cursor=cursor, learning=wave).output.sum().backward()
                self.ledger.release_failure = "compact learned controls"
        self.assertTrue(raised.exception.committed)
        self.assertEqual(region.control_owner.revision, 1)
        self.assertEqual(cursor.next_index, 3)
        self.assertTrue(any(owner.revision == 1 for owner in region.projection_owners))
        self.assertIsNone(region._active_wave)
        self.ledger.release_failure = None
        region.control_owner.retry_cleanup()

    def test_late_sequence_failure_restores_original_activity_not_a_partial_prefix(self):
        region = self.region(width=1)
        cursor = region.new_cursor("cortex:sequence-failure", 1, dtype=torch.float64)
        before = activity(cursor)
        original, calls = region._step, []
        def failing(*args, **options):
            calls.append(options["token_index"])
            if len(calls) == 3:
                raise MemoryError("injected third-token scratch refusal")
            return original(*args, **options)
        with patch.object(region, "_step", failing):
            with self.assertRaisesRegex(MemoryError, "third-token"):
                region.sequence(torch.ones((1, 4, 1), dtype=torch.float64), cursor=cursor)
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(cursor.next_index, 0)
        self.assertEqual(cursor.steps, (0,))
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                self.assertTrue(torch.equal(before[role][name], cursor.states[role][name]))

    def test_preowned_controls_transfer_only_after_success_and_close_idempotently(self):
        source = self.region(width=1)
        projections = {(s, t): source.projections[s + "_" + t].owner
                       for s in X.CORTICAL_ROLES for t in X.CORTICAL_ROLES}
        hooks = self.ledger.hooks()
        controls = X.UltraCorticalControlOwner("cortex:injected:controls", 1, resources=hooks, seed=7)
        self.addCleanup(controls.close)
        self.ledger.deny = "role-view metadata"
        with self.assertRaises(T.UltraTemporalPause):
            X.UltraTorchCorticalRegion("cortex:injected", projections, resources=hooks, control_owner=controls)
        self.ledger.deny = None
        self.assertFalse(controls._closed)
        result = X.UltraTorchCorticalRegion("cortex:injected", projections, resources=hooks, control_owner=controls)
        self.regions.append(result)
        self.assertIs(result.control_owner, controls)
        result.close()
        result.close()
        self.assertTrue(controls._closed)

    def test_compact_restore_rejects_invalid_families_codes_remainders_before_publication(self):
        region = self.region(width=1)
        owner = region.control_owner
        state, signature = owner.get_extra_state(), owner.signature()
        for mutate in (
            lambda value: value.update(version=X.VERSION + 1),
            lambda value: value.update(width=True),
            lambda value: value["codes"].pop("VI"),
            lambda value: value["codes"]["I"].update(threshold=b"\x1b"),
            lambda value: value["remainders"]["I"].update(threshold=b"\x00\x10"),
        ):
            invalid = copy.deepcopy(state)
            mutate(invalid)
            with self.assertRaises(ValueError):
                owner.set_extra_state(invalid)
            self.assertEqual(owner.signature(), signature)
            self.assertEqual(owner.get_extra_state(), state)

    def test_expired_private_learned_read_capability_cannot_resume_a_stream(self):
        owner = self.region(width=1).control_owner
        with owner.learned_read(chunk_bytes=64) as capability:
            stream = owner._iter_learned_chunks(capability=capability, chunk_bytes=64)
            self.assertTrue(next(stream))
        with self.assertRaises(RuntimeError):
            next(stream)

    def test_cursor_capture_and_restore_scratch_denial_do_not_change_original(self):
        region = self.region(width=1)
        cursor = self.sequence(region, torch.ones((1, 2, 1), dtype=torch.float64)).cursor
        before = activity(cursor)
        self.ledger.deny = "closed cursor capture"
        with self.assertRaises(T.UltraTemporalPause):
            cursor.snapshot(learned_binding="d" * 64)
        self.ledger.deny = None
        with cursor.snapshot(learned_binding="d" * 64) as state:
            held = dict(self.ledger.held)
            self.ledger.deny = "staged cursor restore"
            with self.assertRaises(T.UltraTemporalPause):
                region.restore_cursor(state, learned_binding="d" * 64)
            self.ledger.deny = None
            self.assertEqual(self.ledger.held, held)
        for role in X.CORTICAL_ROLES:
            for name in X.STATE_NAMES:
                self.assertTrue(torch.equal(before[role][name], cursor.states[role][name]))


if __name__ == "__main__":
    unittest.main()
