"""Synthetic calibration schedules/receipts only; no brain or device work."""
import copy
import importlib
import unittest
from pathlib import Path

from test_operation_auto_policy import AUTO
from test_whole_path_execution import FakeObservedRuntime, identity, candidate

CALIBRATION = importlib.import_module(AUTO.__package__ + ".native_speed_calibration")
WHOLE = importlib.import_module(AUTO.__package__ + ".whole_path_execution")


class NativeSpeedCalibrationCases(unittest.TestCase):
    def rows(self, durations=None):
        runtime, rows = FakeObservedRuntime(), []
        controls = iter(durations or ([100, 50, 100] * 3))
        for sample, ordered in CALIBRATION.calibration_rounds([candidate(), candidate("native-metal")], candidate(), 3):
            for _index, plan, marker in ordered:
                if sample < 0:
                    continue
                row = runtime.receipt(next(controls), plan=plan)
                row["calibration"] = marker
                self.sign(runtime, row)
                rows.append(row)
        return runtime, rows

    @staticmethod
    def sign(runtime, row):
        row["receiptSha256"] = WHOLE.digest({key: value for key, value in row.items() if key != "receiptSha256"})
        runtime.owned[row["id"]] = row["receiptSha256"]

    def select(self, runtime, rows):
        return WHOLE.select_whole_path_candidate(iter(rows), identity=identity(), current_candidate=candidate(),
            verify_receipt=runtime.verify)

    def test_warmup_is_separate_baselines_bracket_rotated_alternatives_and_pool_indices_stay_original(self):
        current, other = candidate(), candidate("native-metal")
        third = {**copy.deepcopy(other), "planSha256": "c" * 64}
        rounds = [(sample, list(entries)) for sample, entries in CALIBRATION.calibration_rounds([other, current, third], current, 3)]
        self.assertEqual([entry[0] for entry in rounds[0][1]], [1, 0, 2])
        self.assertEqual([entry[0] for entry in rounds[1][1]], [1, 0, 1, 2, 1])
        self.assertEqual([entry[0] for entry in rounds[2][1]], [1, 2, 1, 0, 1])
        self.assertEqual([entry[0] for entry in rounds[3][1]], [1, 0, 1, 2, 1])
        for sample, entries in rounds:
            self.assertEqual([entry[2]["position"] for entry in entries], list(range(len(entries))))
            self.assertTrue(all(entry[2]["round"] == sample for entry in entries))

    def test_schedule_streams_reiterable_pool_without_getitem_or_candidate_list(self):
        class Pool:
            def __len__(self): return 3
            def __iter__(self):
                yield candidate()
                yield candidate("native-metal")
                yield {**candidate("native-metal"), "planSha256": "c" * 64}
        rounds = CALIBRATION.calibration_rounds(Pool(), candidate(), 3)
        sample, entries = next(rounds)
        self.assertEqual(sample, -1)
        self.assertIs(iter(entries), entries)
        self.assertEqual([index for index, _candidate, _marker in entries], [0, 1, 2])

    def test_empty_and_completed_rotation_scans_are_omitted_not_actual_trials(self):
        class Pool:
            def __init__(self, count):
                self.values = [{**candidate(), "planSha256": format(index + 1, "064x")} for index in range(count)]
                self.iterations, self.yielded = 0, 0
            def __len__(self): return len(self.values)
            def __iter__(self):
                self.iterations += 1
                for value in self.values:
                    self.yielded += 1
                    yield value
        for preferred in (False, True):
            pool = Pool(2)
            hint = pool.values[1]["planSha256"] if preferred else None
            rounds = [(sample, list(entries)) for sample, entries in
                CALIBRATION.calibration_rounds(pool, pool.values[0], 3, preferred_plan_sha=hint)]
            self.assertEqual([[index for index, _plan, _marker in entries] for _sample, entries in rounds],
                [[0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
            # The old full empty-tail scans needed 9/17 pool iterations and
            # 18/34 generated values respectively, without another trial.
            self.assertEqual((pool.iterations, pool.yielded), (9, 18) if preferred else (5, 10))
        pool = Pool(10)
        for _sample, entries in CALIBRATION.calibration_rounds(pool, pool.values[0], 3):
            list(entries)
        # Later rotations reread only their 1/2 leading alternatives, not all
        # ten candidates a second time (55 values instead of 90, including
        # the baseline skipped while finding each leading alternative).
        self.assertEqual((pool.iterations, pool.yielded), (7, 55))

    def test_all_baseline_positions_preferences_and_rotations_keep_complete_marker_order(self):
        for count in range(1, 10):
            values = [{**candidate(), "planSha256": format(index + 1, "064x")} for index in range(count)]
            for base in range(count):
                for preferred in (None, *range(count), "missing"):
                    hint = values[preferred]["planSha256"] if type(preferred) is int else "f" * 64 if preferred else None
                    alternatives = [index for index in range(count) if index != base]
                    if type(preferred) is int and preferred != base:
                        alternatives.remove(preferred); alternatives.insert(0, preferred)
                    rounds = CALIBRATION.calibration_rounds(values, values[base], 3, preferred_plan_sha=hint)
                    for sample, entries in rounds:
                        offset = 0 if sample < 0 else sample % max(1, count - 1)
                        rotated = alternatives[offset:] + alternatives[:offset]
                        order = [base]
                        for index in rotated:
                            order.append(index)
                            if sample >= 0: order.append(base)
                        expected = [(index, values[index], {"format": CALIBRATION.FORMAT, "version": 1,
                            "round": sample, "position": position, "baselinePlanSha256": values[base]["planSha256"]})
                            for position, index in enumerate(order)]
                        self.assertEqual(list(entries), expected, (count, base, preferred, sample))

    def test_reservation_bound_covers_every_extra_control(self):
        for count in range(1, 12):
            for samples in range(2, 8):
                emitted = count + samples * (2 * count - 1)
                reserved = (CALIBRATION.reservation_samples(samples) + 1) * count
                self.assertGreaterEqual(reserved, emitted)
        for invalid in (True, 0, 1, 2.0):
            with self.assertRaises(ValueError): CALIBRATION.reservation_samples(invalid)
        with self.assertRaises(ValueError):
            list(CALIBRATION.calibration_rounds([candidate("native-metal")], candidate(), 3))

    def test_repeatable_exact_winner_uses_authenticated_control_brackets(self):
        runtime, rows = self.rows()
        result = self.select(runtime, rows)
        self.assertEqual(result["decision"], "propose-at-quiescence")
        self.assertEqual(result["baselineEvidence"]["samples"], 6)
        self.assertEqual(result["candidateEvidence"]["samples"], 3)
        self.assertTrue(result["calibration"]["validControls"])
        self.assertFalse(result["automaticAdoptionPerformed"])

    def test_small_gain_noise_and_thermal_drift_keep_existing_path(self):
        for values in ([100, 98, 100] * 3, [100, 80, 120] * 3, [100, 75, 140] * 3):
            runtime, rows = self.rows(values)
            self.assertEqual(self.select(runtime, rows)["decision"], "retain-supported-current-fallback")

    def test_restore_rollback_needs_exact_full_current_losing_brackets_for_that_plan(self):
        home, prior = candidate(), candidate("native-metal")
        for defect in (None, "partial", "output", "observer", "unknown"):
            with self.subTest(defect=defect):
                runtime, rows = self.rows([100, 150, 100] * 3)
                if defect == "partial": rows = rows[:6]  # Well-formed but only two measured samples.
                if defect == "output":
                    rows[1]["outputContractSha256"] = "f" * 64
                    self.sign(runtime, rows[1])
                if defect == "observer": runtime.owned.pop(rows[1]["id"])
                actual = WHOLE.select_whole_path_candidate(iter(rows), identity=identity(), current_candidate=home,
                    verify_receipt=runtime.verify,
                    prior_profile_plan_sha256="f" * 64 if defect == "unknown" else prior["planSha256"])
                self.assertEqual(actual["decision"], "retain-supported-current-fallback")
                self.assertEqual(actual["calibration"].get("measuredLosingProfilePlanSha256"),
                    prior["planSha256"] if defect is None else None)

    def test_missing_reordered_or_unclosed_controls_cannot_authorize_candidate(self):
        for transform in (lambda rows: rows[:-1], lambda rows: rows[1:],
                          lambda rows: rows[:2] + rows[3:],
                          lambda rows: rows[:3] + rows[4:6] + rows[3:4] + rows[6:]):
            runtime, rows = self.rows()
            result = self.select(runtime, transform(rows))
            self.assertEqual(result["decision"], "retain-supported-current-fallback")

    def test_pressure_or_output_change_discard_partial_winners(self):
        for field, value in (("eligible", False), ("outputContractSha256", "f" * 64)):
            runtime, rows = self.rows()
            rows[-1][field] = value
            self.sign(runtime, rows[-1])
            self.assertEqual(self.select(runtime, rows)["decision"], "retain-supported-current-fallback")

    def test_public_marker_and_rehash_do_not_supply_source_authority(self):
        runtime, rows = self.rows()
        rows[1]["totalNanoseconds"] = "1"
        rows[1]["receiptSha256"] = WHOLE.digest({key: value for key, value in rows[1].items() if key != "receiptSha256"})
        self.assertEqual(self.select(runtime, rows)["decision"], "retain-supported-current-fallback")

    def test_integer_timing_gates_preserve_precision_at_long_uptime(self):
        duration = 2 ** 80
        runtime, rows = self.rows([duration, duration // 2, duration] * 3)
        self.assertEqual(self.select(runtime, rows)["decision"], "propose-at-quiescence")

    def test_unannotated_rows_cannot_be_mixed_into_a_controlled_selection(self):
        for at in (0, 4, 8):
            runtime, rows = self.rows()
            rows[at].pop("calibration")
            self.sign(runtime, rows[at])
            self.assertEqual(self.select(runtime, rows)["decision"], "retain-supported-current-fallback")

    def test_fastest_repeated_exact_candidate_wins_not_the_first_candidate(self):
        runtime, rows = FakeObservedRuntime(), []
        home, first = candidate(), candidate("native-metal")
        faster = {**first, "planSha256": "c" * 64}
        for sample, ordered in CALIBRATION.calibration_rounds([home, first, faster], home, 3):
            for _index, plan, marker in ordered:
                if sample < 0: continue
                duration = 100 if plan == home else 50 if plan == first else 40
                row = runtime.receipt(duration, plan=plan)
                row["calibration"] = marker
                self.sign(runtime, row)
                rows.append(row)
        result = self.select(runtime, rows)
        self.assertEqual(result["proposedCandidate"], faster)
        self.assertTrue(result["calibration"]["validControls"])

    def test_exact_consumers_bind_schedule_and_marker_to_existing_receipts(self):
        root = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
        for filename in ("operation_auto_policy.py", "cached_whole_operation_auto.py", "prefill_whole_operation_auto.py",
                         "forward_whole_operation_auto.py", "cached_decoder_execution.py", "training_whole_operation.py"):
            source = (root / filename).read_text()
            self.assertIn("for sample, ordered in calibration_rounds(", source, filename)
            self.assertIn("for index, candidate, calibration in ordered:", source, filename)
            self.assertLess(source.index('receipt["calibration"] = calibration'),
                            source.index('receipt["receiptSha256"] = digest'), filename)


if __name__ == "__main__":
    unittest.main()
