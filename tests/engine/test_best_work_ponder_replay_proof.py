"""Exercise exact selected-replay proofs with tiny tensors, not a model."""
from types import SimpleNamespace
import unittest

import torch

from omni_core import best_work_boundary as boundary
from omni_core.native_action_protocol import NativeActionEmissionLedger


def tensor(*values):
    return torch.tensor([values], dtype=torch.long)


class SelectedPonderReplayProofTests(unittest.TestCase):
    def setUp(self):
        ledger = NativeActionEmissionLedger("selected-ponder-replay")
        self.ponder = ledger.register({"kind": "ponder", "arguments": {}},
            step=4, phase="mid-generation", decision_index=0)
        self.prompt = tensor(1, 77)
        self.raw = tensor(1, 77, 68, 243, 162, 155)
        self.frontier = (self.raw, 3, 2, 4)
        self.cue = torch.tensor([[0., .25]])
        # The winner can stop with these three bytes still unpublished.
        self.selected = tensor(1, 77, 68)
        self.point = boundary.capture_ponder_point(self.ponder, self.cue, *self.frontier)

    def replay(self, action=None, *, points=None, publish=True):
        guard = boundary.SelectedEffectBoundary(action, ponder_points=[self.point] if points is None else points)
        witness = boundary.SelectedReplayWitness(guard, self.prompt, self.selected, equal=torch.equal)
        if publish:
            witness.record_visible([68], 0)
        return guard, witness

    def test_matching_proof_only_unpins_when_conditioning_is_accepted(self):
        self.assertEqual(self.point["tail"], [0xF0, 0x9F, 0x98])
        guard, witness = self.replay()
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue.clone(), self.frontier))
        self.assertTrue(witness.pinned)
        with self.assertRaisesRegex(RuntimeError, "diverged before publication"):
            witness.record_visible([69], 1)
        with self.assertRaisesRegex(RuntimeError, "different executable action"):
            guard.check({"kind": "tool", "actionId": "a" * 32})
        guard.accept_ponder_conditioning(4)
        guard.accept_ponder_conditioning(4)  # Entry and exit can accept under one native Ponder.
        with self.assertRaises(ValueError):
            guard.accept_ponder_conditioning(5)
        self.assertTrue(guard.allows_changed_suffix)
        self.assertFalse(guard.world_changed)
        self.assertEqual(guard.ponder_conditioned_at, 4)
        self.assertEqual(guard.ponder_conditioned_point["emissionStart"], 3)
        self.assertFalse(witness.pinned)
        witness.record_visible([69], 1)
        guard.check({"kind": "tool", "actionId": "a" * 32})

    def test_same_cue_and_action_do_not_open_until_public_prefix_is_verified(self):
        guard, witness = self.replay(publish=False)
        self.assertFalse(guard.can_open_ponder(self.ponder, self.cue, self.frontier))
        with self.assertRaises(ValueError):
            guard.accept_ponder_conditioning(4)
        witness.record_visible([68], 0)
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue, self.frontier))

    def test_an_apparent_witness_or_another_owners_witness_cannot_open_ponder(self):
        guard = boundary.SelectedEffectBoundary(None, ponder_points=[self.point])
        guard.prefix_witness = SimpleNamespace(pinned=True, end=3, prompt_length=2)
        self.assertFalse(guard.can_open_ponder(self.ponder, self.cue, self.frontier))
        other, guard.prefix_witness = self.replay()
        self.assertTrue(other.prefix_witness.pinned)
        self.assertFalse(guard.can_open_ponder(self.ponder, self.cue, self.frontier))

    def test_previously_opened_ponder_cannot_move_past_its_verified_publication_cut(self):
        guard = boundary.SelectedEffectBoundary(None, ponder_points=[self.point])
        selected = tensor(1, 77, 68, 243, 162, 155, 131)
        witness = boundary.SelectedReplayWitness(guard, self.prompt, selected, equal=torch.equal)
        witness.record_visible([68], 0)
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue, self.frontier))
        witness.record_visible([243, 162, 155, 131], 4)
        with self.assertRaises(ValueError):
            guard.accept_ponder_conditioning(4)
        self.assertTrue(witness.pinned)

    def test_every_exact_identity_and_frontier_component_is_required(self):
        guard, _ = self.replay()
        for field, value in {
            "kind": "stop", "actionId": "a" * 32, "selectionStep": 3,
            "selectionPhase": "pre-speech", "selectionDecision": 1,
        }.items():
            with self.subTest(field=field):
                self.assertFalse(guard.can_open_ponder({**self.ponder, field: value}, self.cue, self.frontier))
        for frontier in (
            None,
            (tensor(1, 77, 68, 243, 162, 156), 3, 2, 4),
            (self.raw, 4, 2, 4),
            (self.raw, 3, 1, 4),
            (self.raw, 3, 2, 3),
            (tensor(1, 77, 68, 243, 162), 3, 2, 4),
        ):
            with self.subTest(frontier=frontier):
                self.assertFalse(guard.can_open_ponder(self.ponder, self.cue, frontier))
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue, self.frontier))

    def test_same_values_in_a_different_cue_representation_are_not_exact(self):
        guard, _ = self.replay()
        for cue in (
            torch.tensor([[-0., .25]]),  # torch.equal ignores the sign bit of zero.
            self.cue.to(torch.float64),
            self.cue.reshape(-1),
            torch.nn.Parameter(self.cue.clone()),
        ):
            with self.subTest(cue=cue):
                self.assertFalse(guard.can_open_ponder(self.ponder, cue, self.frontier))
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue.clone(), self.frontier))

    def test_capture_rejects_a_complete_or_invalid_tail_and_stale_action_coordinates(self):
        for raw, emission, step, action in (
            (tensor(1, 77, 68, 243, 162, 155, 131), 3, 5, {**self.ponder, "selectionStep": 5}),
            (tensor(1, 77, 68, 243, 68, 155), 3, 4, self.ponder),
            (tensor(1, 77, 68, 228, 131, 131), 3, 4, self.ponder),
            (self.raw, 3, 3, self.ponder),
            (self.raw, 3, 4, {**self.ponder, "selectionDecision": False}),
        ):
            with self.subTest(raw=raw, step=step, action=action):
                self.assertIsNone(boundary.capture_ponder_point(action, self.cue, raw, emission, 2, step))

    def test_native_bfloat16_cue_and_zero_length_tail_are_exactly_supported(self):
        action = {**self.ponder, "selectionStep": 0, "selectionPhase": "pre-speech"}
        cue = self.cue.to(torch.bfloat16)
        frontier = (self.prompt, 2, 2, 0)
        point = boundary.capture_ponder_point(action, cue, *frontier)
        self.assertEqual(point["tail"], [])
        guard, _ = self.replay(points=[point], publish=False)
        self.assertFalse(guard.can_open_ponder(action, self.cue, frontier))
        self.assertTrue(guard.can_open_ponder(action, cue, frontier))

    def test_restored_replay_cannot_inherit_open_authority_from_unaccepted_search(self):
        guard, witness = self.replay()
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue, self.frontier))
        restored = boundary.SelectedEffectBoundary.restore(guard.state())
        with self.assertRaises(ValueError):
            restored.accept_ponder_conditioning(4)
        self.assertIsNone(restored.ponder_conditioned_at)
        self.assertTrue(witness.pinned)
        self.assertFalse(restored.can_open_ponder(self.ponder, self.cue, self.frontier))
        boundary.SelectedReplayWitness(restored, self.prompt, self.selected, equal=torch.equal,
            retained=self.raw, emission_end=3)
        self.assertTrue(restored.can_open_ponder(self.ponder, self.cue, self.frontier))

    def test_accepted_replay_restores_only_at_an_intact_retained_prefix(self):
        guard, _ = self.replay()
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue, self.frontier))
        guard.accept_ponder_conditioning(4)
        saved = guard.state()
        self.assertEqual(saved["ponderConditionedAt"], 4)
        for retained, emission_end in (
            (tensor(1, 77, 69, 243, 162, 155), 3),
            (tensor(1, 77, 68, 243, 162, 156), 3),
            (tensor(1, 77, 68, 243, 162), 3),
            (self.raw, 2),
        ):
            with self.subTest(retained=retained, emission_end=emission_end), self.assertRaises((RuntimeError, ValueError)):
                boundary.SelectedReplayWitness(boundary.SelectedEffectBoundary.restore(saved), self.prompt, self.selected,
                    equal=torch.equal, retained=retained, emission_end=emission_end)
        restored = boundary.SelectedEffectBoundary.restore(saved)
        witness = boundary.SelectedReplayWitness(restored, self.prompt, self.selected, equal=torch.equal,
            retained=tensor(1, 77, 68, 243, 162, 155, 131, 69), emission_end=8)
        self.assertFalse(witness.pinned)
        self.assertEqual(restored.ponder_conditioned_point, self.point)
        witness.record_visible([70], 6)

    def test_ambiguous_or_malformed_stored_sidecars_are_rejected(self):
        guard, _ = self.replay()
        saved = guard.state()
        for points in (
            None, [self.point, self.point],
            [self.point, {**self.point, "actionId": "a" * 32}],
            [self.point, {**self.point, "selectionDecision": 1}],
            [self.point, {**self.point, "actionId": "a" * 32,
                "selectionDecision": 1, "tail": [0xF0, 0x9F, 0x99]}],
            [{**self.point, "selectionDecision": False}],
            [{**self.point, "tail": [0xF0, 0x9F, 0x98, 0x80]}],
            [{**self.point, "tail": [0xF0, 0x8F, 0x98]}],
            [{**self.point, "tail": [0xF0, 0x9F, 0x98], "selectionPhase": "pre-speech"}],
            [{**self.point, "cueSha256": "g" * 64}],
            [{**self.point, "emissionStart": 2}],
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                boundary.SelectedEffectBoundary.restore({**saved, "ponderPoints": points})
        for accepted in (
            {"ponderConditionedAt": 4},
            {"ponderConditionedActionId": self.ponder["actionId"]},
            {"ponderConditionedAt": True, "ponderConditionedActionId": self.ponder["actionId"]},
            {"ponderConditionedAt": 4, "ponderConditionedActionId": "a" * 32},
        ):
            with self.subTest(accepted=accepted), self.assertRaises(ValueError):
                boundary.SelectedEffectBoundary.restore({**saved, **accepted})

    def test_sidecar_normalization_and_state_do_not_alias_callers(self):
        point = {**self.point, "tail": list(self.point["tail"])}
        points = boundary.validate_ponder_points([point])
        guard, _ = self.replay(points=points)
        point["tail"][0] = 0xF1
        exposed = guard.state()
        exposed["ponderPoints"][0]["tail"][0] = 0xF2
        self.assertTrue(guard.can_open_ponder(self.ponder, self.cue, self.frontier))
        self.assertEqual(points[0]["tail"], [0xF0, 0x9F, 0x98])


class LegacySelectedReplayProofTests(unittest.TestCase):
    def test_legacy_boundary_stays_pinned_without_a_ponder_sidecar(self):
        guard = boundary.SelectedEffectBoundary.restore({
            "action": None, "crossed": False, "awaiting": None, "worldChanged": False,
        })
        prompt = tensor(1, 77)
        witness = boundary.SelectedReplayWitness(guard, prompt, tensor(1, 77, 68), equal=torch.equal)
        with self.assertRaisesRegex(RuntimeError, "diverged before publication"):
            witness.record_visible([69], 0)
