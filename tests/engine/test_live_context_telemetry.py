"""Inert scalar/clock fixtures only: no Torch, worker or brain import."""
import ast
import sys
import unittest
from pathlib import Path

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
sys.path.insert(0, str(ENGINE))
from live_context_telemetry import LiveContextTelemetry


class LiveContextTelemetryTests(unittest.TestCase):
    def test_uses_actual_counts_and_bounds_publication_without_timer_generated_values(self):
        now = [0.0]
        sampler = LiveContextTelemetry(monotonic=lambda: now[0], utc_now=lambda: "2026-10-22T20:00:00.000Z")
        first = sampler.observe(17, 100_000_000, 0)
        self.assertEqual(first["tokenCount"], 17)
        self.assertEqual(first["capacityTokens"], 100_000_000)
        now[0] = .1
        self.assertIsNone(sampler.observe(900, 100_000_000, 0))
        now[0] = .25
        self.assertEqual(sampler.observe(947, 100_000_000, 0)["tokenCount"], 947)
        self.assertEqual(set(first), {"format", "tokenCount", "capacityTokens", "attentionEpoch", "observedAt"})

    def test_count_can_shrink_and_zero_is_a_real_measurement_not_a_clock_estimate(self):
        now = [0.0]
        sampler = LiveContextTelemetry(monotonic=lambda: now[0])
        self.assertEqual(sampler.observe(98, 100, 2)["tokenCount"], 98)
        now[0] = 1.0
        self.assertEqual(sampler.observe(0, 100, 3)["tokenCount"], 0)

    def test_rejects_invalid_or_oversized_counts_instead_of_rounding_or_clamping(self):
        for values in [(True, 100, 0), (1.5, 100, 0), (-1, 100, 0), (101, 100, 0), (0, 0, 0), (0, 100, -1), (1 << 53, 1 << 53, 0)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                LiveContextTelemetry().observe(*values)

    def test_only_the_actual_native_occupancy_callback_publishes_worker_context(self):
        tree = ast.parse((ENGINE / "worker.py").read_text())
        callback = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "note_live_context")
        source = ast.get_source_segment((ENGINE / "worker.py").read_text(), callback)
        self.assertIn("self.note_context_occupancy(control_key, request_id, count, maximum)", source)
        self.assertIn("context_telemetry.observe(count, maximum", source)
        self.assertIn('self.notify("chat-context"', source)
        self.assertNotIn(".tolist(", source)
        self.assertNotIn("published_text", source)
        self.assertNotIn("steer_check(", source)


if __name__ == "__main__":
    unittest.main()
