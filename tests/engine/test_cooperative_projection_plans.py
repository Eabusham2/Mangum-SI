"""Pure scheduling checks: no model, device, or runtime construction."""
import copy
import itertools
import unittest

from engine.omni_core.cooperative_projection_plans import group_batch


class CooperativePlanGroupsTests(unittest.TestCase):
    def test_exhaustive_fair_resumable_without_duplicates(self):
        names = ("cpu", "cuda:0", "xpu:0", "npu:0", "tpu:0", "lpu:0", "graphnpu:intel:0")
        expected = {group for size in range(2, len(names) + 1)
                    for group in itertools.combinations(names, size)}
        seen, cursor = [], None
        while True:
            batch = group_batch(names, cursor, limit=4)
            self.assertLessEqual(len(batch.groups), 4)
            seen.extend(batch.groups)
            if len(seen) == 4:
                self.assertEqual(seen[0], names)
                self.assertEqual(seen[1], names[1:])
            if batch.complete:
                self.assertIsNone(batch.cursor)
                self.assertEqual(batch.visited_groups, len(expected))
                break
            cursor = batch.cursor
        self.assertEqual(set(seen), expected)
        self.assertEqual(len(seen), len(expected))
        early = group_batch(names, limit=16).groups
        self.assertTrue(any(len(group) == 3 and "cpu" not in group for group in early))
        self.assertTrue(any(len(group) == 4 and "cpu" in group for group in early))

    def test_checkpoints_do_not_skip_unconsumed_groups_or_mutate_input(self):
        names = ("cpu", "a", "b", "c", "d")
        batch = group_batch(names, limit=8)
        cursor = batch.cursors[2]
        before = copy.deepcopy(cursor)
        resumed = group_batch(names, cursor, limit=3)
        self.assertEqual(resumed.groups, batch.groups[3:6])
        self.assertEqual(cursor, before)
        self.assertEqual(resumed.visited_groups, 6)

    def test_no_cpu_and_cpu_not_first(self):
        for names in (("a", "b", "c", "d", "e"), ("a", "b", "cpu", "c", "d")):
            expected = {group for size in range(2, len(names) + 1)
                        for group in itertools.combinations(names, size)}
            batch = group_batch(names, limit=100)
            self.assertTrue(batch.complete)
            self.assertEqual(set(batch.groups), expected)
            self.assertEqual(len(batch.groups), len(expected))

    def test_small_pools_and_invalid_input(self):
        for names in ((), ("cpu",)):
            self.assertTrue(group_batch(names).complete)
            self.assertEqual(group_batch(names).groups, ())
        self.assertEqual(group_batch(("cpu", "npu:0")).groups, (("cpu", "npu:0"),))
        for names in (("cpu", "cpu"), ("",), (4,)):
            with self.assertRaises(ValueError):
                group_batch(names)
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                group_batch(("cpu", "xpu:0"), limit=limit)

    def test_topology_change_and_corrupt_cursor_restart(self):
        names = ("cpu", "npu:0", "tpu:0")
        initial = group_batch(names)
        self.assertEqual(group_batch(names, {"version": 5}).groups, initial.groups)
        stale = group_batch(("cpu", "lpu:0", "tpu:0"), limit=1).cursor
        self.assertEqual(group_batch(names, stale).groups, initial.groups)
        corrupt = group_batch(names, limit=1).cursor
        corrupt["emitted"] = 3
        self.assertEqual(group_batch(names, corrupt).groups, initial.groups)

    def test_large_inventory_has_bounded_materialized_batch(self):
        names = ("cpu",) + tuple(f"xpu:{i}" for i in range(80))
        batch = group_batch(names, limit=3)
        self.assertEqual(len(batch.groups), 3)
        self.assertEqual(batch.total_groups, (1 << len(names)) - len(names) - 1)
        self.assertFalse(batch.complete)
        self.assertEqual(len(batch.cursor["positions"]), len(names) - 2)


if __name__ == "__main__":
    unittest.main()
