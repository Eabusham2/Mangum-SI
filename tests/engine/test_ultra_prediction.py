"""Small direct packed-transition tests; no brain, providers, UI or training files."""
from __future__ import annotations

import copy
from dataclasses import replace
import importlib
import random
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


PACKAGE = "_omni_ultra_prediction_inert_contract"
ROOT = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package
prediction_module = importlib.import_module(PACKAGE + ".ultra_prediction")
connection_module = importlib.import_module(PACKAGE + ".ultra_connections")
temporal_module = importlib.import_module(PACKAGE + ".ultra_temporal")


class ReservationFailure(RuntimeError):
    pass


class Ledger:
    def __init__(self):
        self.tokens = {}
        self.calls = 0
        self.fail_on = None
        self.released = []

    def reserve(self, size, label):
        self.calls += 1
        if self.calls == self.fail_on:
            raise ReservationFailure(label)
        self.tokens[self.calls] = size
        return self.calls

    def release(self, token):
        if token not in self.tokens:
            raise AssertionError("predictive lease released twice")
        self.tokens.pop(token)
        self.released.append(token)

    def hooks(self):
        return temporal_module.ResourceHooks(self.reserve, self.release)

    def deny_next(self):
        self.fail_on = self.calls + 1


def owner(**options):
    settings = {"owner_id": "brain/region/world", "state_width": 1, "action_width": 1,
                "spatial_width": 1, "max_pending": 8, "max_credited": 256, "seed": 7}
    settings.update(options)
    return prediction_module.UltraPredictiveState(**settings)


def predict(subject, action_id="action-0", **options):
    settings = {"observation_id": ("capture-a", 0)}
    settings.update(options)
    return subject.predict(action_id, [0.0], [1.0], **settings)


def observe(subject, ticket, state=(0.8,), **options):
    settings = {"observation_id": ("capture-a", ticket.origin_observation[1] + 1)}
    settings.update(options)
    return subject.observe_outcome(ticket, state, **settings)


class UltraPredictionTests(unittest.TestCase):
    def test_all_learned_authority_uses_actual_26_level_packed_matrices(self):
        subject = owner()
        saved = subject.snapshot()
        self.assertEqual(set(saved["heads"]), {"transition", "spatial_encoder", "spatial_transition"})
        for name, head in saved["heads"].items():
            matrix = connection_module.UltraConnectionMatrix.from_snapshot(head)
            self.assertEqual(matrix.snapshot()["strengthCodebook"], tuple(range(1, 27)))
            self.assertIs(type(head["signs"]), bytes)
            self.assertIs(type(saved["eligibility"][name]), bytes)
        self.assertEqual(subject.required_payload_bytes(1, 1, 1),
                         4096 + sum(connection_module.UltraConnectionMatrix.from_snapshot(head).packed_authoritative_bytes +
                                    len(saved["eligibility"][name]) + 1024 for name, head in saved["heads"].items()))

    def test_prediction_is_unverified_and_keeps_explicit_origin_and_uncertainty(self):
        subject = owner()
        ticket = predict(subject, spatial_features=[0.1], spatial_frame="application-window")
        self.assertFalse(ticket.verified)
        self.assertFalse(ticket.simulated)
        self.assertEqual(ticket.owner_id, subject.owner_id)
        self.assertEqual(ticket.origin_observation, ("capture-a", 0))
        self.assertEqual(ticket.spatial_frame, "application-window")
        self.assertEqual(ticket.predicted_spatial_delta, (0.0,))
        self.assertEqual(ticket.uncertainty, 1)
        self.assertEqual(subject.revision, 0)
        self.assertEqual(subject.snapshot()["credited"], [])

    def test_prediction_retry_is_idempotent_and_conflicting_input_is_rejected(self):
        subject = owner()
        first = predict(subject)
        before = subject.snapshot()
        self.assertEqual(predict(subject), first)
        self.assertEqual(subject.snapshot(), before)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            subject.predict("action-0", [0.5], [1], observation_id=("capture-a", 0))
        self.assertEqual(subject.snapshot(), before)

    def test_real_outcome_learns_once_and_duplicate_does_not_reapply_credit(self):
        subject = owner(learning_rate=1)
        ticket = predict(subject)
        before = subject.snapshot()
        result = observe(subject, ticket)
        self.assertEqual(result.status, "credited")
        self.assertGreater(result.changed_contacts, 0)
        self.assertEqual(subject.revision, 1)
        self.assertNotEqual(subject.snapshot()["heads"], before["heads"])
        committed = subject.snapshot()
        duplicate = observe(subject, ticket)
        self.assertEqual(duplicate.status, "duplicate")
        self.assertEqual(duplicate.changed_contacts, 0)
        self.assertEqual(subject.snapshot(), committed)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            observe(subject, ticket, state=[-0.8])
        with self.assertRaisesRegex(ValueError, "reused"):
            predict(subject)

    def test_observed_consequence_error_changes_predictions_in_the_right_direction(self):
        subject = owner()
        baseline = predict(subject, "first")
        first_error = abs(0.8 - baseline.predicted_state[0])
        observe(subject, baseline)
        for index in range(1, 32):
            ticket = predict(subject, f"action-{index}", observation_id=("capture-a", 2 * index))
            observe(subject, ticket)
        learned = predict(subject, "last", observation_id=("capture-a", 100))
        self.assertLess(abs(0.8 - learned.predicted_state[0]), first_error / 2)
        self.assertLess(learned.state_uncertainty, baseline.state_uncertainty)

    def test_wrong_saturated_prediction_still_receives_corrective_credit(self):
        subject = owner(learning_rate=1)
        saved = subject.snapshot()
        saved["heads"]["transition"] = connection_module.UltraConnectionMatrix.from_values(
            1, 5, [0, 1, 0, 0, 1], [1, 26, 1, 1, 26]).snapshot()
        subject = prediction_module.UltraPredictiveState.restore(saved, owner_id=subject.owner_id)
        first = predict(subject)
        self.assertGreater(first.predicted_state[0], 0.999)
        observe(subject, first, state=[-0.8])
        for index in range(1, 32):
            ticket = predict(subject, f"correct-{index}", observation_id=("capture-a", 2 * index))
            observe(subject, ticket, state=[-0.8])
        corrected = predict(subject, "after-correction", observation_id=("capture-a", 100))
        self.assertLess(corrected.predicted_state[0], 0)

    def test_parallel_contacts_keep_their_identity_and_receive_direct_credit(self):
        subject = owner(learning_rate=1)
        saved = subject.snapshot()
        matrix = connection_module.UltraConnectionMatrix.from_snapshot(saved["heads"]["transition"])
        matrix = matrix.with_parallel_contact(0, 1, sign=1, strength=3)
        saved["heads"]["transition"] = matrix.snapshot()
        saved["eligibility"]["transition"] += b"\x00\x00"
        subject = prediction_module.UltraPredictiveState.restore(saved, owner_id=subject.owner_id)
        before = tuple(subject._heads["transition"].parallel.iter_contacts())[0]
        ticket = predict(subject)
        observe(subject, ticket, state=[-0.8])
        after = tuple(subject._heads["transition"].parallel.iter_contacts())[0]
        self.assertEqual(after.contact_id, before.contact_id)
        self.assertEqual((after.row, after.column), (before.row, before.column))
        self.assertLess(after.weight, before.weight)

    def test_simulation_scores_never_become_observed_outcomes_or_learning(self):
        subject = owner()
        ticket = predict(subject, simulated=True)
        self.assertTrue(ticket.simulated)
        self.assertEqual(subject.snapshot()["pending"], [])
        before = subject.snapshot()
        score = subject.score_simulation(ticket, [0.7])
        self.assertEqual(score.status, "simulated")
        self.assertIsNone(score.outcome_observation)
        self.assertEqual(score.changed_contacts, 0)
        self.assertEqual(subject.snapshot(), before)
        with self.assertRaisesRegex(ValueError, "simulated"):
            observe(subject, ticket)
        self.assertEqual(subject.snapshot(), before)

    def test_later_evidence_is_required_and_forged_or_foreign_tickets_do_not_learn(self):
        subject = owner()
        ticket = predict(subject)
        before = subject.snapshot()
        for incoming in (replace(ticket, owner_id="another-brain"), replace(ticket, ordinal=50),
                         replace(ticket, predicted_state=(0.5,))):
            with self.assertRaises(ValueError):
                observe(subject, incoming)
            self.assertEqual(subject.snapshot(), before)
        with self.assertRaisesRegex(ValueError, "after"):
            observe(subject, ticket, observation_id=("capture-a", 0))
        self.assertEqual(subject.snapshot(), before)

    def test_new_capture_session_can_supply_actual_outcome_without_fake_elapsed_time(self):
        subject = owner()
        ticket = predict(subject)
        result = observe(subject, ticket, observation_id=("new-capture", 0))
        self.assertEqual(result.outcome_observation, ("new-capture", 0))

    def test_missing_spatial_observations_have_no_fabricated_position_or_credit(self):
        subject = owner()
        ticket = predict(subject)
        self.assertIsNone(ticket.predicted_spatial_delta)
        self.assertIsNone(ticket.spatial_uncertainty)
        self.assertIsNone(ticket.spatial_frame)
        before = subject.snapshot()["heads"]["spatial_transition"]
        result = observe(subject, ticket)
        self.assertFalse(result.spatial_comparable)
        self.assertIsNone(result.spatial_error)
        self.assertEqual(subject.snapshot()["heads"]["spatial_transition"], before)

    def test_spatial_credit_requires_consistent_explicit_reference_frame(self):
        subject = owner()
        ticket = predict(subject, spatial_features=[-0.2], spatial_frame="viewport-a")
        before = subject.snapshot()["heads"]["spatial_transition"]
        result = observe(subject, ticket, spatial_features=[0.3], spatial_frame="viewport-b")
        self.assertFalse(result.spatial_comparable)
        self.assertEqual(subject.snapshot()["heads"]["spatial_transition"], before)
        with self.assertRaisesRegex(ValueError, "identifier"):
            predict(subject, "no-frame", spatial_features=[0.1])
        with self.assertRaisesRegex(ValueError, "requires"):
            predict(subject, "no-spatial", spatial_frame="fake-coordinates")

    def test_actual_relative_motion_teaches_spatial_head_and_encoder_not_gps_labels(self):
        subject = owner(learning_rate=1)
        original = subject.snapshot()["heads"]
        spatial_credits = []
        for index in range(24):
            position = -0.8 if index % 2 == 0 else 0.1
            next_position = 0.8 if index % 2 == 0 else -0.6
            ticket = predict(subject, f"move-{index}", observation_id=("capture-a", 2 * index),
                             spatial_features=[position], spatial_frame="normalized-app-features")
            result = observe(subject, ticket, state=[0.7 if index % 2 == 0 else -0.5],
                             spatial_features=[next_position], spatial_frame="normalized-app-features")
            self.assertTrue(result.spatial_comparable)
            spatial_credits.append(result)
        learned = subject.snapshot()["heads"]
        self.assertNotEqual(learned["spatial_transition"], original["spatial_transition"])
        self.assertNotEqual(learned["spatial_encoder"], original["spatial_encoder"])
        self.assertEqual(subject.snapshot()["calibration"]["spatial_count"], 24)
        self.assertNotIn("gps", repr(subject.snapshot()).lower())

    def test_pending_and_durable_ledger_limits_pause_without_forgetting(self):
        subject = owner(max_pending=1, max_credited=1)
        ticket = predict(subject)
        before = subject.snapshot()
        with self.assertRaises(temporal_module.UltraTemporalPause):
            predict(subject, "too-many")
        self.assertEqual(subject.snapshot(), before)
        observe(subject, ticket)
        second = predict(subject, "second")
        before = subject.snapshot()
        with self.assertRaises(temporal_module.UltraTemporalPause):
            observe(subject, second)
        self.assertEqual(subject.snapshot(), before)

    def test_prediction_reservation_failure_does_not_consume_identity(self):
        ledger = Ledger()
        subject = owner(resources=ledger.hooks())
        before, held = subject.snapshot(), dict(ledger.tokens)
        ledger.deny_next()
        with self.assertRaises(ReservationFailure):
            predict(subject)
        self.assertEqual(subject.snapshot(), before)
        self.assertEqual(ledger.tokens, held)
        ledger.fail_on = None
        self.assertEqual(predict(subject).ordinal, 0)

    def test_credit_reservation_or_scratch_failure_is_atomic_and_retryable(self):
        for offset in (1, 2):
            ledger = Ledger()
            subject = owner(resources=ledger.hooks())
            ticket = predict(subject)
            before, held = subject.snapshot(), dict(ledger.tokens)
            ledger.fail_on = ledger.calls + offset
            with self.subTest(offset=offset), self.assertRaises(ReservationFailure):
                observe(subject, ticket)
            self.assertEqual(subject.snapshot(), before)
            self.assertEqual(ledger.tokens, held)
            ledger.fail_on = None
            self.assertEqual(observe(subject, ticket).status, "credited")

    def test_packed_learning_failure_cannot_partially_commit_other_heads(self):
        ledger = Ledger()
        subject = owner(resources=ledger.hooks(), learning_rate=1)
        ticket = predict(subject, spatial_features=[0.1], spatial_frame="app")
        before, held = subject.snapshot(), dict(ledger.tokens)
        original = connection_module.UltraConnectionMatrix.apply_eligibility
        calls = []

        def fail_second(matrix, entries, **settings):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("second head failed before canonical commit")
            return original(matrix, entries, **settings)

        with patch.object(connection_module.UltraConnectionMatrix, "apply_eligibility", fail_second):
            with self.assertRaisesRegex(RuntimeError, "second head"):
                observe(subject, ticket, spatial_features=[0.8], spatial_frame="app")
        self.assertEqual(subject.snapshot(), before)
        self.assertEqual(ledger.tokens, held)

    def test_snapshot_restore_keeps_pending_credit_and_exactly_once_receipts(self):
        subject = owner()
        first = predict(subject)
        observe(subject, first)
        pending = predict(subject, "pending", observation_id=("capture-a", 2),
                          spatial_features=[0.2], spatial_frame="app")
        saved = subject.snapshot()
        restored = prediction_module.UltraPredictiveState.restore(saved, owner_id=subject.owner_id)
        self.assertEqual(restored.snapshot(), saved)
        self.assertEqual(observe(restored, first).status, "duplicate")
        self.assertEqual(observe(restored, pending, spatial_features=[0.3], spatial_frame="app").status, "credited")
        self.assertEqual(subject.snapshot(), saved)

    def test_fork_rebinds_owner_and_isolates_mutable_credit_without_losing_history(self):
        subject = owner()
        historical = predict(subject)
        observe(subject, historical)
        pending = predict(subject, "pending", observation_id=("capture-a", 2))
        before = subject.snapshot()
        fork = subject.fork("brain/region/private-branch")
        self.assertEqual(observe(fork, replace(historical, owner_id=fork.owner_id)).status, "duplicate")
        fork_pending = replace(pending, owner_id=fork.owner_id)
        self.assertEqual(observe(fork, fork_pending).status, "credited")
        self.assertEqual(subject.snapshot(), before)
        self.assertNotEqual(fork.revision, subject.revision)
        for name in subject._heads:
            self.assertIs(subject._heads[name].signs, before["heads"][name]["signs"])

    def test_constructor_is_local_rng_only_and_preserves_ordinary_random_state(self):
        before = random.getstate()
        first, second = owner(seed=3), owner(seed=3)
        self.assertEqual(first.snapshot(), second.snapshot())
        self.assertEqual(random.getstate(), before)

    def test_restore_failure_releases_resident_pending_and_credited_leases(self):
        subject = owner()
        ticket = predict(subject)
        observe(subject, ticket)
        predict(subject, "pending")
        for failure in (1, 2, 3):
            ledger = Ledger()
            ledger.fail_on = failure
            with self.subTest(failure=failure), self.assertRaises(ReservationFailure):
                prediction_module.UltraPredictiveState.restore(subject.snapshot(), owner_id=subject.owner_id,
                                                                resources=ledger.hooks())
            self.assertEqual(ledger.tokens, {})

    def test_invalid_packed_strength_code_is_rejected_and_lease_is_released(self):
        subject = owner()
        saved, ledger = subject.snapshot(), Ledger()
        streams = saved["heads"]["transition"]
        streams["strengths"] = bytes([streams["strengths"][0] | 31]) + streams["strengths"][1:]
        with self.assertRaises(ValueError):
            prediction_module.UltraPredictiveState.restore(saved, owner_id=subject.owner_id,
                                                            resources=ledger.hooks())
        self.assertEqual(ledger.tokens, {})

    def test_corrupt_snapshots_cannot_change_owner_invent_certainty_or_promote_simulation(self):
        subject = owner()
        ticket = predict(subject)
        observe(subject, ticket)
        predict(subject, "pending")
        saved = subject.snapshot()
        changes = [lambda state: state.update(owner_id="other-brain"),
                   lambda state: state.update(version=True),
                   lambda state: state.update(revision=50),
                   lambda state: state["calibration"].update(state_count=500),
                   lambda state: state["calibration"].update(state_squared_error=float("nan")),
                   lambda state: state["pending"][0]["prediction"].update(simulated=True),
                   lambda state: state["pending"][0]["prediction"].update(owner_id="other-brain"),
                   lambda state: state["pending"][0].update(inputs=(0, 0, 0, 0, 0)),
                   lambda state: state["heads"]["transition"].update(shape=(2, 5)),
                   lambda state: state["credited"][0]["report"].update(status="simulated"),
                   lambda state: state["credited"][0].update(outcome_sha256="bad")]
        for change in changes:
            corrupt, ledger = copy.deepcopy(saved), Ledger()
            change(corrupt)
            with self.subTest(change=change), self.assertRaises(ValueError):
                prediction_module.UltraPredictiveState.restore(corrupt, owner_id=subject.owner_id,
                                                                resources=ledger.hooks())
            self.assertEqual(ledger.tokens, {})

    def test_only_bounded_finite_embeddings_are_retained_not_raw_content(self):
        subject = owner()
        for state in ("raw user content", b"raw", [float("nan")], [100], [True], [0, 1]):
            with self.subTest(state=state), self.assertRaises(ValueError):
                subject.predict("invalid", state, [1], observation_id=("capture-a", 0))
        self.assertEqual(subject.snapshot()["pending"], [])
        with self.assertRaises(ValueError):
            subject.predict("invalid", [0], [1], observation_id=("capture-a", True))

    def test_close_releases_every_owned_allocation_once(self):
        ledger = Ledger()
        subject = owner(resources=ledger.hooks())
        first = predict(subject)
        observe(subject, first)
        predict(subject, "pending")
        self.assertGreater(len(ledger.tokens), 1)
        subject.close()
        subject.close()
        self.assertEqual(ledger.tokens, {})
        with self.assertRaises(RuntimeError):
            subject.snapshot()


if __name__ == "__main__":
    unittest.main()
