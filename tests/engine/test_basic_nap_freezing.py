"""Selective Basic native-gradient components, never a Brain or Decoder.

Reuses the existing tiny two-matrix factory/ABI3/real-ledger fixture. Original
packed bytes stay native; dense matrices appear only in analytic assertions.
This is not Nap sampling, consolidation, a model run, or lifecycle proof.
"""
import unittest
from unittest.mock import patch

import torch

from tests.engine import test_basic_learning as F
from omni_core import basic_learning as L


class BasicNapFreezingCases(unittest.TestCase):
    setUpClass = classmethod(F.BasicLearningCases.setUpClass.__func__)
    retire_native = classmethod(F.BasicLearningCases.retire_native.__func__)
    setUp = F.BasicLearningCases.setUp
    retire_scratch = F.BasicLearningCases.retire_scratch
    pager = F.BasicLearningCases.pager
    bind_activity = F.BasicLearningCases.bind_activity
    born = F.BasicLearningCases.born
    matrix = F.BasicLearningCases.matrix
    raw = staticmethod(F.BasicLearningCases.raw)

    def two(self):
        return self.born(declarations=(
            F.F.BasicMatrixDeclaration("old", F.BasicOwnerLayout(4, 3), .125),
            F.F.BasicMatrixDeclaration("new", F.BasicOwnerLayout(2, 4), .125)))

    @staticmethod
    def inputs():
        return torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)

    def test_frozen_old_native_weights_still_pass_exact_input_gradients_to_new_capacity(self):
        domain = self.two()
        old, new = domain._owners["old"], domain._owners["new"]
        before = {owner: (owner._canonical_state, owner._digests()) for owner in (old, new)}
        old_weight, _ = self.matrix(old); new_weight, _ = self.matrix(new)
        inputs = self.inputs()
        with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
            step.freeze_parameters_except((new,))
            output = new(old(inputs))
            loss = output.sum() * 100
            loss.backward()
            expected = torch.full_like(output, 100.) @ new_weight @ old_weight
            self.assertTrue(torch.allclose(inputs.grad, expected, atol=1e-6))
            names = tuple(row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM basic_derivatives"))
            self.assertEqual(names, ("new",))
            self.assertIs(old._canonical_state, before[old][0])
            self.assertEqual(old._digests(), before[old][1])
            inputs.grad = None; output = loss = None
        self.assertEqual(old._digests(), before[old][1])
        self.assertIs(old._canonical_state, before[old][0])
        self.assertNotEqual(new._digests(), before[new][1])
        self.assertIsNone(domain._learning_step)

    def test_all_frozen_wave_preserves_native_bytes_and_private_rng(self):
        domain = self.two(); old, new = domain._owners.values()
        before = tuple((owner._canonical_state, owner._digests()) for owner in (old, new))
        rng = domain._rng_state()
        inputs = self.inputs()
        with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
            step.freeze_parameters_except(())
            output = new(old(inputs)); loss = output.sum(); loss.backward()
            self.assertIsNotNone(inputs.grad)
            self.assertEqual(step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0], 0)
            inputs.grad = None; output = loss = None
        self.assertEqual(tuple((owner._canonical_state, owner._digests()) for owner in (old, new)), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))

    def test_controller_independently_rejects_frozen_owner_derivative(self):
        domain = self.two(); old, new = domain._owners["old"], domain._owners["new"]
        before = old._digests()
        with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
            step.freeze_parameters_except((new,))
            with self.assertRaisesRegex(RuntimeError, "frozen owner"):
                step.controller.basic_groups.stage_group(old, "weights", 0, torch.ones(12))
            self.assertEqual(step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0], 0)
        self.assertEqual(old._digests(), before)

    def test_journal_injected_frozen_derivative_is_rejected_before_any_canonical_update(self):
        domain = self.two(); old, new = domain._owners["old"], domain._owners["new"]
        before = tuple(owner._digests() for owner in (old, new)); rng = domain._rng_state()
        with self.assertRaisesRegex(RuntimeError, "frozen owner"):
            with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
                step.freeze_parameters_except((new,))
                # Deliberately bypass normal staging in this test-only exact
                # journal; the publication guard must independently catch it.
                step.controller.database.execute("INSERT INTO basic_derivatives VALUES(?,?,?,?,?)",
                    ("old", "weights", 0, 12, torch.ones(12).numpy().tobytes()))
                step.controller.database.commit()
        self.assertEqual(tuple(owner._digests() for owner in (old, new)), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))

    def test_partition_cannot_be_reissued_or_installed_after_a_forward(self):
        domain = self.two(); old, new = domain._owners["old"], domain._owners["new"]
        with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
            step.freeze_parameters_except((new,))
            with self.assertRaisesRegex(RuntimeError, "issued once"):
                step.freeze_parameters_except((old, new))
            self.assertFalse(step.parameter_updates_enabled(old))
            self.assertTrue(step.parameter_updates_enabled(new))
        inputs = self.inputs()
        with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
            output = old(inputs)
            with self.assertRaisesRegex(RuntimeError, "before any causal work"):
                step.freeze_parameters_except((new,))
            loss = output.sum(); loss.backward()
            inputs.grad = None; output = loss = None

    def test_normal_wave_has_no_partition_and_keeps_both_native_derivatives(self):
        domain = self.two(); old, new = domain._owners["old"], domain._owners["new"]
        inputs = self.inputs()
        with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
            self.assertIsNone(step._parameter_partition())
            output = new(old(inputs)); loss = output.sum() * 100; loss.backward()
            names = tuple(row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM basic_derivatives ORDER BY owner"))
            self.assertEqual(names, ("new", "old"))
            inputs.grad = None; output = loss = None

    def test_ordinary_nap_default_freezes_slow_contacts_and_explicit_wave_can_replace_it_once(self):
        domain = self.born(declarations=(
            F.F.BasicMatrixDeclaration("decoder.old", F.BasicOwnerLayout(4, 3), .125),
            F.F.BasicMatrixDeclaration("decoder.slow", F.BasicOwnerLayout(2, 4), .125)))
        old, slow = domain._owners["decoder.old"], domain._owners["decoder.slow"]
        decoder = domain._root._modules["decoder"]
        decoder.__dict__["_nap_memory_present"] = True
        # The policy-module closure is covered separately with genuine Nap
        # levels. This actual Basic operator fixture has no decoder constructor.
        with patch("omni_core.nap_state.ordinary_frozen_nap_modules", return_value=(slow,)) as policy:
            before = slow._digests(); inputs = self.inputs()
            with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
                self.assertTrue(step.parameter_updates_enabled(old))
                self.assertFalse(step.parameter_updates_enabled(slow))
                output = slow(old(inputs)); loss = output.sum() * 100; loss.backward()
                self.assertIsNotNone(inputs.grad)
                names = tuple(row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM basic_derivatives"))
                self.assertEqual(names, ("decoder.old",))
                inputs.grad = None; output = loss = None
            self.assertEqual(slow._digests(), before)
            with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
                step.freeze_parameters_except((slow,))
                self.assertFalse(step.parameter_updates_enabled(old))
                self.assertTrue(step.parameter_updates_enabled(slow))
                with self.assertRaisesRegex(RuntimeError, "issued once"):
                    step.freeze_parameters_except((old, slow))
            self.assertEqual(policy.call_count, 2)

    def test_never_nap_wave_does_not_scan_new_memory_modules(self):
        domain = self.two()
        with patch("omni_core.nap_state.ordinary_frozen_nap_modules", side_effect=AssertionError("unexpected traversal")):
            with L.basic_packed_online_step((domain.root,), learning_rate=1.) as step:
                self.assertIsNone(step._parameter_partition())

    def test_reset_only_wave_publishes_fresh_native_a_zero_b_and_actual_private_rng(self):
        domain = self.born(declarations=(
            F.F.BasicMatrixDeclaration("old", F.BasicOwnerLayout(4, 3), .125),
            F.F.BasicMatrixDeclaration("a", F.BasicOwnerLayout(2, 4), .125),
            F.F.BasicMatrixDeclaration("b", F.BasicOwnerLayout(4, 2), .125)))
        old, a, b = (domain._owners[name] for name in ("old", "a", "b"))
        before, rng, head = old._canonical_state, domain._rng_state(), domain._learning_head
        generator = torch.Generator(device="cpu"); generator.set_state(rng)
        expected = torch.randint(0, 3, (8,), dtype=torch.int8, generator=generator) - 1
        with L.basic_packed_online_step((domain.root,), learning_rate=0.) as step:
            step.reset_contact_owners(((a, None), (b, 0)))
        self.assertIs(old._canonical_state, before)
        self.assertTrue(torch.equal(self.matrix(a)[0].reshape(-1), expected.to(torch.float32) * .125))
        self.assertTrue(bool(self.matrix(b)[0].eq(0).all()))
        self.assertTrue(torch.equal(domain._rng_state(), generator.get_state()))
        self.assertFalse(torch.equal(domain._rng_state(), rng))
        self.assertEqual(domain._learning_head[0], head[0] + 1)

    def test_reset_request_is_rejected_in_capture_wave_and_cannot_mix_derivatives(self):
        domain = self.two(); old, new = domain._owners["old"], domain._owners["new"]
        original = tuple(owner._canonical_state for owner in domain._owners.values()); rng = domain._rng_state()
        with L.basic_packed_online_step((domain.root,), learning_rate=0., capture_only=True) as step:
            with self.assertRaisesRegex(ValueError, "reset-only"):
                step.reset_contact_owners(((new, None),))
        with self.assertRaisesRegex(RuntimeError, "reset-only wave cannot mix"):
            with L.basic_packed_online_step((domain.root,), learning_rate=0.) as step:
                step.reset_contact_owners(((new, 0),))
                inputs = self.inputs(); output = new(old(inputs)); loss = output.sum(); loss.backward()
                inputs.grad = None; output = loss = None
        self.assertEqual(tuple(owner._canonical_state for owner in domain._owners.values()), original)
        self.assertTrue(torch.equal(domain._rng_state(), rng))

    def test_capture_only_reads_actual_derivatives_then_restores_rng_head_and_bytes(self):
        domain = self.two(); old, new = domain._owners["old"], domain._owners["new"]
        before = tuple((owner._canonical_state, owner._digests()) for owner in (old, new))
        rng, head = domain._rng_state(), domain._learning_head
        inputs = self.inputs(); captured = []
        with L.basic_packed_online_step((domain.root,), learning_rate=1., capture_only=True) as step:
            step.freeze_parameters_except((new,))
            noise = step._random.draw((4,), dtype=torch.float32, device="cpu", normal=True)
            output = new(old(inputs)); loss = output.sum() * 100; loss.backward()
            for owner, stream, group, values in step.controller.basic_groups.gradients():
                captured.append((owner.owner_id, stream, group, values.clone()))
            inputs.grad = None; output = loss = noise = None
        self.assertTrue(captured)
        self.assertEqual({entry[0] for entry in captured}, {"new"})
        self.assertTrue(any(bool(entry[3].ne(0).any()) for entry in captured))
        self.assertEqual(tuple((owner._canonical_state, owner._digests()) for owner in (old, new)), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        self.assertIs(domain._learning_head, head)
        self.assertIsNone(domain._learning_step)

    def test_capture_only_cannot_publish_even_if_caller_requests_commit(self):
        domain = self.two(); head = domain._learning_head
        with L.basic_packed_online_step((domain.root,), learning_rate=1., capture_only=True) as step:
            with self.assertRaisesRegex(RuntimeError, "capture-only wave cannot publish"):
                step.controller.commit()
        self.assertIs(domain._learning_head, head)

    def test_capture_only_refuses_preexisting_snapshot_instead_of_discarding_other_work(self):
        domain = self.two()
        snapshot = F.S.BasicBatchSnapshot.capture(domain)
        try:
            with self.assertRaisesRegex(RuntimeError, "fresh source snapshot|original ready same-thread domain"):
                with L.basic_packed_online_step((domain.root,), learning_rate=1., capture_only=True):
                    self.fail("borrowed capture cannot begin")
            self.assertIs(domain._batch_snapshot, snapshot)
        finally:
            snapshot.restore(); snapshot.close()


if __name__ == "__main__": unittest.main()
