"""Published selection math on numeric fixtures only; no brain/model import."""
import ast
from dataclasses import FrozenInstanceError
import importlib.util
import math
from pathlib import Path
import random
import sys
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "engine/omni_core/nap_selection.py"
SPEC = importlib.util.spec_from_file_location("_omni_nap_selection_component", SOURCE)
M = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = M
SPEC.loader.exec_module(M)


def products(gradients, development):
    alignment = [math.fsum(a * b for a, b in zip(gradient, development)) for gradient in gradients]
    return alignment, lambda row: (
        math.fsum(a * b for a, b in zip(gradients[row], other)) for other in gradients
    )


class NapSelectionTests(unittest.TestCase):
    def select(self, alignment=(3.0, 2.0, 1.0), row=None, **options):
        arguments = dict(learning_rate=0.5, top_k=1, random_count=0, rng=None)
        arguments.update(options)
        return M.select_nap_dreams(alignment, row, **arguments)

    def test_identity_hessian_correction_changes_second_pick(self):
        alignment, row = products(((2.0, 0.0), (1.9, 0.0), (0.0, 1.0)), (1.0, 1.0))
        seen = []
        def observe(index):
            seen.append(index)
            return row(index)
        result = self.select(alignment, observe, top_k=2)
        # Initial [1, .95, .5]; after pick 0, subtract .25*[4, 3.8, 0].
        self.assertEqual(result.greedy_indices, (0, 2))
        self.assertEqual(result.greedy_scores, (1.0, 0.5))
        self.assertEqual(result.selected_indices, (0, 2))
        self.assertEqual(result.random_indices, ())
        self.assertEqual(seen, [0])

    def test_learning_rate_and_its_square_have_separate_effects(self):
        alignment, row = products(((2.0, 0.0), (1.9, 0.0), (0.0, 1.0)), (1.0, 1.0))
        result = self.select(alignment, row, top_k=2, learning_rate=0.01)
        self.assertEqual(result.greedy_indices, (0, 1))
        self.assertAlmostEqual(result.greedy_scores[1], 0.019 - 0.0001 * 3.8, places=15)

    def test_negative_off_diagonal_can_increase_remaining_importance(self):
        alignment, row = products(((1.0, 0.0), (-1.0, 2.0), (0.0, 0.9)), (2.0, 1.0))
        result = self.select(alignment, row, learning_rate=1.0, top_k=2)
        self.assertEqual(result.greedy_indices, (0, 1))
        self.assertEqual(result.greedy_scores, (2.0, 1.0))

    def test_double_precision_does_not_round_nearby_scores_to_float32(self):
        result = self.select((1.0, 1.0 + 2.0 ** -40), learning_rate=1.0)
        self.assertEqual(result.greedy_indices, (1,))
        self.assertEqual(result.greedy_scores, (1.0 + 2.0 ** -40,))

    def test_ties_choose_earliest_available_original_index(self):
        seen = []
        def row(index):
            seen.append(index)
            return iter((0.0, 0.0, 0.0))
        result = self.select((1.0, 1.0, 1.0), row, top_k=3)
        self.assertEqual(result.greedy_indices, (0, 1, 2))
        self.assertEqual(seen, [0, 1])

    def test_negative_alignment_is_not_silently_discarded(self):
        self.assertEqual(self.select((-2.0, -1.0, -3.0)).greedy_indices, (1,))

    def test_input_scores_and_gram_rows_are_not_mutated(self):
        values, rows = [4.0, 3.0], [[2.0, 1.0], [1.0, 2.0]]
        self.select(values, rows.__getitem__, top_k=2)
        self.assertEqual(values, [4.0, 3.0])
        self.assertEqual(rows, [[2.0, 1.0], [1.0, 2.0]])

    def test_single_pick_never_reads_an_unneeded_gram_row(self):
        def forbidden(_):
            self.fail("single choice does not require a Gram row")
        self.assertEqual(self.select(row=forbidden).greedy_indices, (0,))

    def test_diversity_draws_only_from_remaining_without_replacement(self):
        bounds = []
        def rng(stop):
            bounds.append(stop)
            return 0
        result = self.select((10, 9, 8, 7, 6), lambda _: iter((0,) * 5),
            top_k=2, random_count=3, rng=rng)
        self.assertEqual(result.greedy_indices, (0, 1))
        self.assertEqual(result.random_indices, (2, 4, 3))
        self.assertEqual(bounds, [3, 2, 1])
        self.assertEqual(set(result.selected_indices), set(range(5)))

    def test_local_rng_is_repeatable_without_touching_process_rng(self):
        before = random.getstate()
        first = self.select(range(20), random_count=8, rng=random.Random(2048).randrange)
        second = self.select(range(20), random_count=8, rng=random.Random(2048).randrange)
        different = self.select(range(20), random_count=8, rng=random.Random(4096).randrange)
        self.assertEqual(first, second)
        self.assertNotEqual(first.random_indices, different.random_indices)
        self.assertEqual(before, random.getstate())
        self.assertEqual(len(set(first.selected_indices)), 9)

    def test_random_only_selection_needs_no_gram(self):
        result = self.select(top_k=0, random_count=2, rng=lambda stop: stop - 1)
        self.assertEqual(result.greedy_indices, ())
        self.assertEqual(result.random_indices, (2, 1))
        self.assertEqual(result.greedy_scores, ())

    def test_zero_count_does_not_call_rng(self):
        result = self.select((), top_k=0, rng=lambda _: self.fail("unexpected RNG draw"))
        self.assertEqual(result.selected_indices, ())

    def test_result_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.select().greedy_indices = (2,)

    def test_invalid_counts_fail_before_callbacks(self):
        for field in ("top_k", "random_count"):
            for value in (-1, 1.5, True, "2", None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.select(row=lambda _: self.fail("invalid count read Gram"),
                        rng=lambda _: self.fail("invalid count consumed RNG"), **{field: value})

    def test_excessive_combined_selection_is_not_clamped(self):
        for top_k, random_count in ((4, 0), (0, 4), (2, 2)):
            with self.subTest(top_k=top_k), self.assertRaisesRegex(ValueError, "exceeds"):
                self.select(row=lambda _: self.fail("excessive count read Gram"), top_k=top_k,
                    random_count=random_count, rng=lambda _: self.fail("excessive count consumed RNG"))

    def test_invalid_rates_are_rejected(self):
        for rate in (0.0, -0.1, math.inf, -math.inf, math.nan, True, "0.1", complex(1, 0), 10 ** 1000):
            with self.subTest(rate=repr(rate)), self.assertRaises(ValueError):
                self.select(learning_rate=rate)

    def test_unrepresentable_squared_rate_or_scaled_product_is_rejected(self):
        for rate in (1e-300, 1e300):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "squared"):
                self.select(row=lambda _: (0, 0, 0), top_k=2, learning_rate=rate)
        with self.assertRaisesRegex(ValueError, "scaled alignment"):
            self.select((1e308,), learning_rate=10.0)

    def test_invalid_alignment_is_rejected(self):
        for alignment in (None, 3, [True], ["1"], [math.nan], [math.inf], [complex(1, 1)]):
            with self.subTest(alignment=repr(alignment)), self.assertRaises(ValueError):
                self.select(alignment)

    def test_alignment_iterator_is_closed_on_success_failure_and_cancellation(self):
        for scenario in ("success", "invalid", "cancelled"):
            closed, stopped = [], False
            def source():
                nonlocal stopped
                try:
                    yield 3.0
                    if scenario == "invalid":
                        yield math.nan
                    elif scenario == "cancelled":
                        stopped = True
                        yield from (2.0 for _ in range(1024))
                    else:
                        yield 2.0
                finally:
                    closed.append(True)
            with self.subTest(scenario=scenario):
                if scenario == "success":
                    self.assertEqual(self.select(source()).greedy_indices, (0,))
                else:
                    with self.assertRaises(InterruptedError if scenario == "cancelled" else ValueError):
                        self.select(source(), cancelled=lambda: stopped)
                self.assertEqual(closed, [True])

    def test_missing_or_malformed_callbacks_are_rejected(self):
        cases = ({"row": 4}, {"top_k": 2}, {"random_count": 1}, {"rng": 4}, {"cancelled": 3})
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.select(**options)

    def test_short_long_invalid_and_negative_diagonal_gram_rows_fail(self):
        rows = (None, (), (1, 0), (1, 0, 0, 0), (-1, 0, 0), (1, math.nan, 0),
            (1, math.inf, 0), (1, True, 0), (1, "0", 0))
        for row in rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.select(row=lambda _, row=row: row, top_k=2, random_count=1,
                    rng=lambda _: self.fail("invalid Gram consumed RNG"))

    def test_long_row_reads_only_one_extra_value_before_rejecting(self):
        visited = []
        def row(_):
            for index in range(100):
                visited.append(index)
                yield 0.0
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.select(row=row, top_k=2)
        self.assertEqual(visited, [0, 1, 2, 3])

    def test_nonfinite_correction_or_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Gram correction"):
            self.select((1, 0), lambda _: (1, 1e308), top_k=2, learning_rate=10.0)
        with self.assertRaisesRegex(ValueError, "corrected score"):
            self.select((1e308, 1e308), lambda _: (0, -1e308), top_k=2, learning_rate=1.0)

    def test_invalid_streamed_row_releases_its_borrowed_lifetime(self):
        closed = []
        def row(_):
            try:
                yield 0.0
                yield math.nan
                self.fail("invalid row continued")
            finally:
                closed.append(True)
        with self.assertRaises(ValueError):
            self.select(row=row, top_k=2)
        self.assertEqual(closed, [True])

    def test_out_of_range_non_integer_rng_draws_are_rejected(self):
        for draw in (-1, 2, True, 0.5, None):
            with self.subTest(draw=draw), self.assertRaisesRegex(ValueError, "RNG returned"):
                self.select(random_count=1, rng=lambda _, draw=draw: draw)

    def test_cancelled_before_selection_runs_no_score_or_rng_callback(self):
        with self.assertRaises(InterruptedError):
            self.select(row=lambda _: self.fail("cancelled read Gram"), top_k=2,
                random_count=1, rng=lambda _: self.fail("cancelled drew RNG"), cancelled=lambda: True)

    def test_cancellation_after_row_before_random_draw_returns_no_partial_result(self):
        stopped = False
        def row(_):
            nonlocal stopped
            yield from (0.0, 0.0, 0.0)
            stopped = True
        with self.assertRaises(InterruptedError):
            self.select(row=row, top_k=2, random_count=1,
                rng=lambda _: self.fail("cancelled drew RNG"), cancelled=lambda: stopped)

    def test_cancellation_contract_requires_a_boolean(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.select(cancelled=lambda: 0)

    def test_no_neural_runtime_or_global_random_module_imports(self):
        parsed = ast.parse(SOURCE.read_text())
        imports = {name.name.split(".")[0] for node in ast.walk(parsed)
            if isinstance(node, ast.Import) for name in node.names}
        imports.update(node.module.split(".")[0] for node in ast.walk(parsed)
            if isinstance(node, ast.ImportFrom) and node.module)
        self.assertTrue(imports <= {"__future__", "dataclasses", "math", "numbers", "typing"})


if __name__ == "__main__":
    unittest.main()
