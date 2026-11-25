"""Small stdlib-only Ultra neuron vectors; never construct or train a brain."""

import importlib.util
import math
from pathlib import Path
import random
import struct
import sys
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "ultra_dynamics.py"
SPEC = importlib.util.spec_from_file_location("isolated_ultra_dynamics", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
UltraNeuronDynamics = MODULE.UltraNeuronDynamics


class UltraDynamicsTests(unittest.TestCase):
    def test_seeded_initialization_is_owned_and_deterministic(self):
        before = random.getstate()
        first = UltraNeuronDynamics(4, seed=42)
        second = UltraNeuronDynamics(4, seed=42)
        different = UltraNeuronDynamics(4, seed=43)
        self.assertEqual(before, random.getstate())
        self.assertEqual(first.capture(), second.capture())
        self.assertNotEqual(first.capture(), different.capture())
        self.assertEqual(first.advance([0.1, 0.3, -0.2, 1.0]),
                         second.advance([0.1, 0.3, -0.2, 1.0]))

    def test_forward_changes_activity_not_learned_controls_or_update_remainders(self):
        cells = UltraNeuronDynamics(3)
        before = cells.capture()
        output = cells.advance([0.7, -0.2, 0.3])
        after = cells.capture()
        for name in before:
            if name.startswith(("controls/", "updates/")):
                self.assertEqual(before[name], after[name])
        self.assertNotEqual(before["activity/membrane"], after["activity/membrane"])
        self.assertTrue(all(math.isfinite(value) for value in output.activity))
        self.assertIsNone(output.compartments)

    def test_experience_differentiates_controls_without_neuron_presets(self):
        cells = UltraNeuronDynamics(2, seed=6, learning_rate=0.03)
        before = cells.inspect_controls()
        targets = (0.7, 0.15)
        initial_loss = None
        final_losses = []
        for step in range(180):
            output = cells.advance([0.4, 0.4])
            errors = [target - activity for target, activity in zip(targets, output.activity)]
            loss = sum(error * error for error in errors)
            if initial_loss is None:
                initial_loss = loss
            if step >= 160:
                final_losses.append(loss)
            cells.learn(errors)
        after = cells.inspect_controls()
        self.assertTrue(any(before[name]["codes"] != after[name]["codes"] for name in before))
        self.assertNotEqual(after["threshold"]["codes"][0] - before["threshold"]["codes"][0],
                            after["threshold"]["codes"][1] - before["threshold"]["codes"][1])
        self.assertLess(sum(final_losses) / len(final_losses), initial_loss)
        self.assertTrue(all(value.typecode == "b" for value in cells._controls.values()))
        self.assertTrue(all(-26 <= code <= 26 for values in cells._controls.values() for code in values))

    def test_quantized_learning_accumulates_small_updates(self):
        cells = UltraNeuronDynamics(1, seed=8, learning_rate=0.0005)
        original = cells.inspect_controls()["threshold"]["codes"]
        for _ in range(150):
            output = cells.advance([0.3])
            cells.learn([0.7 - output.activity[0]])
        self.assertNotEqual(original, cells.inspect_controls()["threshold"]["codes"])
        self.assertTrue(any(value != 0 for values in cells._updates.values() for value in values))

    def test_learning_must_be_explicit_and_cannot_double_commit(self):
        cells = UltraNeuronDynamics(1)
        with self.assertRaisesRegex(RuntimeError, "advanced transition"):
            cells.learn([1.0])
        cells.advance([0.4])
        cells.learn([0.2])
        snapshot = cells.capture()
        with self.assertRaisesRegex(RuntimeError, "already committed"):
            cells.learn([0.2])
        self.assertEqual(snapshot, cells.capture())

    def test_frontier_exposes_detached_activity_and_precise_learning_boundary(self):
        cells = UltraNeuronDynamics(2)
        self.assertEqual(cells.frontier(), {"step": 0, "learned_step": -1, "learning_pending": False,
                                          "activity": (0.0, 0.0), "best_pick": False, "delta": 0.0})
        output = cells.advance([0.4, 0.2], internal_delta=0.25, best_pick=True)
        frontier = cells.frontier()
        self.assertEqual(frontier["step"], 1)
        self.assertEqual(frontier["learned_step"], -1)
        self.assertTrue(frontier["learning_pending"])
        self.assertEqual(frontier["activity"], output.activity)
        self.assertTrue(frontier["best_pick"])
        self.assertEqual(frontier["delta"], 0.25)
        frontier["step"] = 99
        self.assertEqual(cells.frontier()["step"], 1)
        cells.learn([0.1, -0.1])
        self.assertFalse(cells.frontier()["learning_pending"])
        self.assertEqual(cells.frontier()["learned_step"], 1)
        cells.advance([0.3, 0.1])
        self.assertEqual(cells.frontier()["step"], 2)
        self.assertTrue(cells.frontier()["learning_pending"])
        self.assertEqual(cells.frontier(), cells.fork().frontier())

    def test_branch_inputs_and_independent_nonlinear_states_only_in_best_pick(self):
        unbalanced = UltraNeuronDynamics(1, seed=14)
        balanced = unbalanced.fork()
        for _ in range(3):
            left = unbalanced.advance([0.0], best_pick=True, branch_inputs=([4.0], [0.0]))
            right = balanced.advance([0.0], best_pick=True, branch_inputs=([2.0], [2.0]))
        self.assertNotEqual(left.activity, right.activity)
        self.assertNotEqual(left.compartments[0], left.compartments[1])
        before = unbalanced.capture()
        unbalanced.advance([0.9], best_pick=False)
        unbalanced.learn([0.1])
        after = unbalanced.capture()
        for name in before:
            if "/branch" in name:
                self.assertEqual(before[name], after[name], name)
        self.assertIsNone(unbalanced.advance([0.1]).compartments)
        with self.assertRaisesRegex(ValueError, "require Best Pick"):
            unbalanced.advance([0.1], branch_inputs=([0.1], [0.2]))

    def test_branch_routes_mix_and_timing_can_learn_from_distinct_evidence(self):
        cells = UltraNeuronDynamics(2, seed=13, learning_rate=0.04)
        original = cells.inspect_controls()
        for step in range(120):
            positive_phase = step % 4 < 2
            output = cells.advance([0.0, 0.0], best_pick=True, internal_delta=0.5,
                                   branch_inputs=([0.9 if positive_phase else -0.7, 0.2],
                                                  [0.1, 0.8 if positive_phase else -0.6]))
            cells.learn([(0.7 if positive_phase else -0.5) - output.activity[0],
                         (-0.4 if positive_phase else 0.6) - output.activity[1]])
        learned = cells.inspect_controls()
        for family in ("route", "mix", "tau"):
            self.assertTrue(any(original["branch" + str(branch) + "_" + family]["codes"]
                                != learned["branch" + str(branch) + "_" + family]["codes"]
                                for branch in range(2)), family)

    def test_response_filters_persist_then_decay_after_an_impulse(self):
        cells = UltraNeuronDynamics(1, seed=10)
        pulse = cells.advance([1.0], internal_delta=0.2)
        responses = [pulse.response[0]]
        for _ in range(100):
            responses.append(cells.advance([0.0], internal_delta=0.2).response[0])
        self.assertGreater(max(responses[1:]), responses[0])
        self.assertLess(responses[-1], max(responses) * 0.001)
        self.assertTrue(all(value >= 0.0 for value in responses))

    def test_temporary_modulation_changes_but_does_not_rewrite_controls(self):
        cells = UltraNeuronDynamics(1, seed=3)
        # An explicit positive outcome teaches useful facilitation; subsequent
        # forward-only activity must retain those exact learned codes.
        for _ in range(50):
            output = cells.advance([0.3])
            cells.learn([0.8 - output.activity[0]])
        before = cells.capture()
        outputs = [cells.advance([0.0], internal_delta=0.5) for _ in range(100)]
        after = cells.capture()
        self.assertNotEqual(outputs[0].modulation, outputs[-1].modulation)
        self.assertAlmostEqual(outputs[-1].modulation[0], 1.0, places=4)
        for name in before:
            if name.startswith(("controls/", "updates/")):
                self.assertEqual(before[name], after[name])

    def test_local_competition_suppresses_competing_drive_without_equal_fire_target(self):
        cells = UltraNeuronDynamics(2, seed=0)
        cells.advance([1.0, 0.0])
        output = cells.advance([1.0, 0.0])
        self.assertGreater(output.competition[1], output.competition[0])
        self.assertNotEqual(output.activity[0], output.activity[1])

    def test_no_refractory_wait_or_one_spike_per_step_limit(self):
        cells = UltraNeuronDynamics(1, seed=9)
        outputs = [cells.advance([8.0]) for _ in range(10)]
        self.assertTrue(any(output.spikes[0] > 1 for output in outputs))
        self.assertGreater(outputs[-1].spikes[0], 0)

    def test_eligibility_retains_delayed_credit_then_decays_not_knowledge(self):
        cells = UltraNeuronDynamics(1, seed=2)
        cells.advance([0.4])
        first = cells._eligibility["threshold"][0]
        self.assertNotEqual(first, 0)
        learned_before = {name: value for name, value in cells.capture().items() if name.startswith("controls/")}
        for _ in range(80):
            cells.advance([0.0])
        self.assertLess(abs(cells._eligibility["threshold"][0]), abs(first))
        self.assertEqual(learned_before,
                         {name: value for name, value in cells.capture().items() if name.startswith("controls/")})

    def test_reset_clears_activity_preserves_learned_state_and_remainders(self):
        cells = UltraNeuronDynamics(1)
        cells.advance([0.4], best_pick=True)
        cells.learn([0.6])
        before = cells.capture()
        cells.reset_activity()
        after = cells.capture()
        for name in before:
            if name.startswith(("controls/", "updates/")):
                self.assertEqual(before[name], after[name])
        self.assertEqual(cells.advance([0.0]).activity, (0.0,))

    def test_snapshot_resume_matches_activity_learning_and_branch_state_exactly(self):
        cells = UltraNeuronDynamics(3, seed=99)
        cells.advance([0.2, 0.5, -0.1], best_pick=True)
        cells.learn([0.3, -0.1, 0.1])
        restored = UltraNeuronDynamics(3)
        restored.restore(cells.capture())
        for current in ([0.3, 0.1, 0.2], [-0.2, 0.0, 0.8]):
            self.assertEqual(cells.advance(current, best_pick=True, internal_delta=0.5),
                             restored.advance(current, best_pick=True, internal_delta=0.5))
            self.assertEqual(cells.learn([0.1, -0.2, 0.1]), restored.learn([0.1, -0.2, 0.1]))
            self.assertEqual(cells.capture(), restored.capture())

    def test_fork_isolates_learning_and_every_activity_buffer(self):
        source = UltraNeuronDynamics(2)
        source.advance([0.4, 0.6], best_pick=True)
        unchanged = source.capture()
        branch = source.fork()
        branch.advance([0.8, -0.9], best_pick=True)
        branch.learn([-0.3, 0.2])
        self.assertEqual(source.capture(), unchanged)
        self.assertNotEqual(source.capture(), branch.capture())
        for name in source._controls:
            self.assertIsNot(source._controls[name], branch._controls[name])

    def test_snapshot_validation_is_complete_atomic_and_rejects_nonfinite_activity(self):
        cells = UltraNeuronDynamics(2)
        cells.advance([0.1, 0.3])
        valid = cells.capture()
        corruptions = []
        missing = dict(valid)
        del missing["activity/branch1"]
        corruptions.append(missing)
        extra = dict(valid, unknown=b"no")
        corruptions.append(extra)
        invalid_code = dict(valid)
        invalid_code["controls/threshold"] = b"\x7f\x00"
        corruptions.append(invalid_code)
        invalid_float = dict(valid)
        invalid_float["activity/membrane"] = struct.pack("<ff", float("nan"), 0.0)
        corruptions.append(invalid_float)
        invalid_remainder = dict(valid)
        invalid_remainder["updates/threshold"] = struct.pack("<hh", 4096, 0)
        corruptions.append(invalid_remainder)
        short = dict(valid)
        short["eligibility/threshold"] = b""
        corruptions.append(short)
        for malformed in corruptions:
            with self.assertRaises(ValueError):
                cells.restore(malformed)
            self.assertEqual(valid, cells.capture())

    def test_local_surrogate_matches_quantized_transition_derivatives(self):
        cells = UltraNeuronDynamics(2, seed=15)
        cells.advance([0.4, 0.7], best_pick=True, branch_inputs=([0.9, 0.1], [0.2, 0.8]),
                      internal_delta=0.4)
        boundary = cells.capture()
        previous_credit = {name: values[0] for name, values in cells._eligibility.items()}
        arguments = {"best_pick": True, "branch_inputs": ([0.2, -0.1], [0.9, 0.5]), "internal_delta": 0.4}
        cells.advance([0.6, -0.2], **arguments)
        for name in cells._controls:
            outputs = []
            for direction in (-1, 1):
                modified = dict(boundary)
                codes = list(modified["controls/" + name])
                code = codes[0] if codes[0] < 128 else codes[0] - 256
                codes[0] = (code + direction) % 256
                modified["controls/" + name] = bytes(codes)
                variant = UltraNeuronDynamics(2)
                variant.restore(modified)
                outputs.append(variant.advance([0.6, -0.2], **arguments).activity[0])
            numerical = (outputs[1] - outputs[0]) * 13
            surrogate = (cells._eligibility[name][0]
                         - previous_credit[name] * math.exp(-0.4 / 16)) / 1024
            self.assertAlmostEqual(numerical, surrogate, delta=0.004, msg=name)

    def test_counter_overflow_rejects_the_whole_transition_atomically(self):
        cells = UltraNeuronDynamics(1)
        for _ in range(5):
            cells.advance([8.0])
        changed = cells.capture()
        changed["spike_counts"] = struct.pack("<Q", (1 << 64) - 1)
        cells.restore(changed)
        before = cells.capture()
        with self.assertRaisesRegex(OverflowError, "spike counter"):
            cells.advance([8.0])
        self.assertEqual(before, cells.capture())

    def test_header_rejects_invalid_boundary_and_noncanonical_boolean(self):
        cells = UltraNeuronDynamics(1)
        valid = cells.capture()
        fields = list(MODULE._HEADER.unpack(valid["header"]))
        fields[4] = (1 << 63)
        malformed = dict(valid, header=MODULE._HEADER.pack(*fields))
        with self.assertRaisesRegex(ValueError, "metadata"):
            cells.restore(malformed)
        cells.advance([0.1], best_pick=True)
        before = cells.capture()
        encoded = bytearray(before["header"])
        encoded[-9] = 2
        with self.assertRaisesRegex(ValueError, "canonical"):
            cells.restore(dict(before, header=bytes(encoded)))
        self.assertEqual(before, cells.capture())

    def test_bad_inputs_and_clock_are_nonmutating(self):
        cells = UltraNeuronDynamics(2)
        before = cells.capture()
        for inputs, arguments in (([float("inf"), 0], {}), ([0], {}), ([0, 1], {"elapsed": -1}),
                                  ([0, 1], {"elapsed": 1, "internal_delta": 1}),
                                  ([0, 1], {"best_pick": "yes"}), ([True, 1], {})):
            with self.assertRaises(ValueError):
                cells.advance(inputs, **arguments)
            self.assertEqual(before, cells.capture())
        cells.advance([0.0, 0.0], internal_delta=0.0)
        self.assertEqual(before, cells.capture())

    def test_extreme_finite_inputs_do_not_produce_nan_or_unbounded_activity(self):
        cells = UltraNeuronDynamics(3, learning_rate=1.0)
        for _ in range(30):
            output = cells.advance([1e308, -1e308, 0.0], internal_delta=1e308, best_pick=True)
            cells.learn([1e308, -1e308, 0.0])
            self.assertTrue(all(math.isfinite(value) and -1.0 <= value <= 1.0 for value in output.activity))

    def test_inventory_accounts_for_every_persistent_buffer_and_compact_control(self):
        cells = UltraNeuronDynamics(7)
        cells.advance([0.1] * 7, best_pick=True)
        inventory = cells.inventory()
        snapshot = cells.capture()
        self.assertEqual(inventory["payload_bytes"], sum(len(value) for value in snapshot.values()))
        self.assertEqual(inventory["payload_bytes"], cells.required_bytes(7))
        self.assertEqual({item["name"] for item in inventory["buffers"]}, set(snapshot))
        self.assertEqual(inventory["learned_bytes"] + inventory["transient_bytes"]
                         + inventory["metadata_bytes"], inventory["payload_bytes"])
        self.assertEqual(inventory["learned_bytes"], 7 * 14 * 3)
        self.assertGreater(inventory["resident_bytes"], inventory["payload_bytes"])
        self.assertGreater(inventory["python_overhead_bytes"], 0)
        self.assertNotIn("torch", MODULE.__dict__)


if __name__ == "__main__":
    unittest.main()
