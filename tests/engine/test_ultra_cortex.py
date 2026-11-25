"""Isolated six-role numeric ownership fixtures; never an app/brain instance."""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import random
import sys
import threading
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
# A namespace package reads the actual pure Ultra modules, not omni_core's
# neural-runtime __init__. No fake implementations or substituted cell rules.
PACKAGE = "owned_ultra_cortex_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = namespace
C = importlib.import_module(PACKAGE + ".ultra_cortex")


class UltraCorticalRegionTests(unittest.TestCase):
    def test_six_real_roles_and_36_independent_packed_projection_owners(self):
        region = C.UltraCorticalRegion("region:main", 3, seed=41)
        self.assertEqual(tuple(region.cells), C.CORTICAL_ROLES)
        self.assertEqual(len({id(cell) for cell in region.cells.values()}), 6)
        self.assertEqual(len(region.connections), 36)
        self.assertTrue(all(matrix.shape == (3, 3) for matrix in region.connections.values()))
        before = region.capture()
        result = region.advance([1, .5, -.2], context=[.2, .1, .3])
        self.assertEqual((result.revision, result.step), (1, 1))
        self.assertEqual(len(result.roles), 6)
        self.assertEqual(result.activity, result.roles[4])
        for role in C.CORTICAL_ROLES:
            self.assertNotEqual(before["cells"][role], region.capture()["cells"][role])

    def test_construction_and_advancement_do_not_touch_global_rng(self):
        state = random.getstate()
        left = C.UltraCorticalRegion("same", 2, seed=123)
        right = C.UltraCorticalRegion("same", 2, seed=123)
        self.assertEqual(left.capture(), right.capture())
        for _ in range(4):
            self.assertEqual(left.advance([.2, .8]), right.advance([.2, .8]))
        self.assertEqual(state, random.getstate())

    def test_step_reads_only_the_previous_role_boundary(self):
        region = C.UltraCorticalRegion("causal", 2, seed=5)
        first = region.advance([1, 1])
        # With zero old activity, input enters IV. Other roles must not see
        # that new IV value in the same synchronous recurrent boundary.
        comparison = C.UltraCorticalRegion("causal", 2, seed=5).advance([0, 0])
        for index, role in enumerate(C.CORTICAL_ROLES):
            if role != "IV":
                self.assertEqual(first.roles[index], comparison.roles[index])
        self.assertNotEqual(first.roles[3], comparison.roles[3])

    def test_local_learning_changes_real_discrete_connections_and_cell_controls(self):
        region = C.UltraCorticalRegion("learning", 2, seed=7)
        original = region.capture()
        changed = 0
        for _ in range(80):
            region.advance([1.0, .8], context=[.7, .4])
            report = region.learn([1.0, .9])
            changed += report["changedContacts"]
        self.assertGreater(changed, 0)
        after = region.capture()
        self.assertNotEqual(original["connections"], after["connections"])
        self.assertTrue(any(original["cells"][role] != after["cells"][role] for role in C.CORTICAL_ROLES))
        with self.assertRaisesRegex(ValueError, "new, not-yet-credited"):
            region.learn([1, 1])

    def test_capture_restore_reproduces_next_output_and_learning(self):
        region = C.UltraCorticalRegion("resume", 2, seed=33)
        for _ in range(3):
            region.advance([.1, .8], best_pick=True, branch_inputs=[[.2, .3], [.5, .1]])
            region.learn([.7, .2])
        captured = region.capture()
        expected = region.advance([.4, -.2])
        expected_report = region.learn([.3, .9])
        expected_state = region.capture()
        region.restore(captured)
        self.assertEqual(region.advance([.4, -.2]), expected)
        self.assertEqual(region.learn([.3, .9]), expected_report)
        self.assertEqual(region.capture(), expected_state)

    def test_private_branch_learning_does_not_mutate_canonical_state(self):
        region = C.UltraCorticalRegion("private", 2, seed=99)
        region.advance([.8, .3])
        canonical = region.capture()
        branch = region.fork()
        branch.learn([1, 1])
        branch.advance([.2, .9], best_pick=True, branch_inputs=[[.8, .2], [.1, .9]])
        branch.learn([.9, .9])
        self.assertEqual(region.capture(), canonical)
        self.assertNotEqual(branch.capture(), canonical)

    def test_parallel_contacts_keep_separate_learning_credit_and_restore(self):
        region = C.UltraCorticalRegion("parallel", 2, seed=8)
        key = ("IV", "V")
        matrix = region.connections[key].with_parallel_contact(0, 0, sign=1, strength=1, resistance=0)
        matrix = matrix.with_parallel_contact(0, 0, sign=1, strength=1, resistance=15)
        region.replace_connections({key: matrix}, expected_revision=0)
        self.assertEqual(region.topology_commits, 1)
        self.assertEqual(region.parallel_eligibility[key], {0: 0, 1: 0})
        for _ in range(3):
            region.advance([1, .7])
            region.learn([1, .5])
        # A valid nearly-earned delayed-credit boundary exposes the different
        # resistance thresholds without needing a large training run.
        near_boundary = region.capture()
        near_boundary["parallelEligibility"]["IV>V"] = ((0, 255), (1, 255))
        region.restore(near_boundary)
        region.advance([1, .7])
        region.learn([1, .5])
        records = tuple(region.connections[key].parallel.iter_contacts())
        self.assertEqual(tuple(contact.contact_id for contact in records), (0, 1))
        self.assertNotEqual(region.parallel_eligibility[key][0], region.parallel_eligibility[key][1])
        saved = region.capture()
        region.restore(saved)
        self.assertEqual(region.capture(), saved)
        damaged = copy.deepcopy(saved)
        damaged["parallelEligibility"]["IV>V"] = ((1, 0),)
        with self.assertRaisesRegex(ValueError, "closure"):
            region.restore(damaged)
        self.assertEqual(region.capture(), saved)

    def test_topology_replacement_is_revision_checked_and_preserves_other_owners(self):
        region = C.UltraCorticalRegion("topology", 2, seed=2)
        key = ("I", "II")
        baseline = region.capture()
        matrix = region.connections[key].with_parallel_contact(1, 1, sign=-1, strength=26)
        region.replace_connections({key: matrix}, expected_revision=0)
        self.assertEqual(region.revision, 1)
        self.assertEqual(region.steps, 0)
        region.restore(region.capture())
        for name, projection in baseline["connections"].items():
            if name != "I>II":
                self.assertEqual(region.capture()["connections"][name], projection)
        current = region.capture()
        with self.assertRaisesRegex(ValueError, "stale"):
            region.replace_connections({key: matrix}, expected_revision=0)
        self.assertEqual(region.capture(), current)

    def test_bad_restore_is_atomic_even_after_other_candidates_validate(self):
        region = C.UltraCorticalRegion("atomic", 2, seed=12)
        region.advance([1, 0])
        canonical = region.capture()
        damaged = copy.deepcopy(canonical)
        damaged["connections"]["VI>VI"]["strengths"] = b""
        with self.assertRaises(ValueError):
            region.restore(damaged)
        self.assertEqual(region.capture(), canonical)

    def test_restore_refuses_foreign_owner_or_missing_role(self):
        region = C.UltraCorticalRegion("owner", 2)
        for damaged in (dict(region.capture(), owner="other"), region.capture()):
            if damaged["owner"] == "owner":
                del damaged["cells"]["III"]
            with self.assertRaises(ValueError):
                region.restore(damaged)

    def test_restore_rejects_counterfeit_activity_or_learning_frontier_atomically(self):
        region = C.UltraCorticalRegion("closure", 2, seed=8)
        region.advance([.6, .8])
        region.learn([.9, .4])
        canonical = region.capture()
        damaged_states = []
        for value in ((1e308, 0), (.123456, 0)):
            damaged = copy.deepcopy(canonical)
            damaged["activities"]["I"] = value
            damaged_states.append(damaged)
        damaged_states.append(dict(canonical, learningPending=True))
        damaged_states.append(dict(canonical, revision=3))
        for damaged in damaged_states:
            with self.assertRaises(ValueError):
                region.restore(damaged)
            self.assertEqual(region.capture(), canonical)

    def test_resource_denial_preserves_activity_and_learning_frontier(self):
        deny = False
        leases = []
        def admit(amount, label):
            if deny:
                raise MemoryError("allocation paused")
            leases.append([amount, label, False])
            current = leases[-1]
            return lambda: current.__setitem__(2, True)
        region = C.UltraCorticalRegion("resources", 2, admit=admit)
        region.advance([.2, .4])
        canonical = region.capture()
        deny = True
        for operation in (lambda: region.advance([1, 1]), lambda: region.learn([1, 1]),
                          lambda: region.restore(canonical), region.fork):
            with self.assertRaises(MemoryError):
                operation()
            self.assertEqual(region.capture(), canonical)
        self.assertTrue(all(released for _amount, _label, released in leases))

    def test_invalid_input_or_branch_scope_does_not_mutate(self):
        region = C.UltraCorticalRegion("inputs", 2)
        canonical = region.capture()
        for operation in (lambda: region.advance([True, 1]), lambda: region.advance([float("nan"), 1]),
                          lambda: region.advance([1, 1], internal_delta=0),
                          lambda: region.advance([1, 1], branch_inputs=[[1, 1], [0, 0]])):
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(region.capture(), canonical)

    def test_resource_callback_cannot_reenter_and_overwrite_newer_activity(self):
        region = C.UltraCorticalRegion("reentrant", 2)
        canonical = region.capture()
        region._admit = lambda _amount, _label: region.advance([1, 1])
        with self.assertRaisesRegex(RuntimeError, "reenter"):
            region.advance([.2, .3])
        self.assertEqual(region.capture(), canonical)

    def test_simultaneous_mutators_cannot_share_a_canonical_transition(self):
        region = C.UltraCorticalRegion("concurrent", 2)
        entered, proceed = threading.Event(), threading.Event()
        failures = []
        def reserve(_amount, _label):
            entered.set()
            if not proceed.wait(3):
                raise TimeoutError("controlled fixture did not release admission")
            return lambda: None
        region._admit = reserve
        def worker():
            try:
                region.advance([.2, .3])
            except BaseException as error:
                failures.append(error)
        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(entered.wait(3))
            with self.assertRaisesRegex(RuntimeError, "active transition"):
                region.advance([1, 1])
        finally:
            proceed.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(region.steps, 1)

    def test_inventory_matches_every_actual_numeric_payload(self):
        region = C.UltraCorticalRegion("inventory", 3)
        inventory = region.inventory()
        self.assertEqual(inventory["numericPayloadBytes"], region.required_payload_bytes(3))
        snapshot = region.capture()
        self.assertEqual(inventory["cellPayloadBytes"], sum(len(value) for values in snapshot["cells"].values() for value in values.values()))
        self.assertFalse(inventory["processRssMeasured"])
        self.assertFalse(inventory["nativeHostIntegrationComplete"])


if __name__ == "__main__":
    unittest.main()
