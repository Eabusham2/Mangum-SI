"""Constructor-free RSI routing checks; no saved or complete brain is used."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from omni_core.weight_space_actions import materialize_weight_evolution


class WeightSpaceActionTests(unittest.TestCase):
    def owner(self):
        return SimpleNamespace(_literal_tool_route_arguments=Mock(return_value=None),
            _materialize_internal_action=Mock(return_value=None),
            _materialized_tool_action_matches_schema=Mock(return_value=True))

    def schemas(self, grant="auto"):
        return [{"id": "brain.weights", "grant": grant,
                 "actions": ["inspect", "propose", "assist", "native-stop"]}]

    def test_off_does_not_decode_or_invent_a_proposal(self):
        owner = self.owner()
        self.assertIsNone(materialize_weight_evolution(owner, self.schemas("off"), "", None))
        owner._materialize_internal_action.assert_not_called()

    def test_native_rsi_decodes_only_enabled_evolution_actions(self):
        owner = self.owner()
        selected = {"toolId": "brain.weights", "action": "assist", "arguments": {"objective": "Resolve looping"}}
        owner._materialize_internal_action.return_value = selected
        self.assertEqual(materialize_weight_evolution(owner, self.schemas(), "", "state"), selected)
        narrowed = owner._materialize_internal_action.call_args.kwargs["schemas"]
        self.assertEqual(narrowed[0]["actions"], ["propose", "assist"])

    def test_general_unlearning_uses_its_explicit_target_not_a_fabricated_objective(self):
        owner = self.owner()
        schemas = self.schemas()
        schemas[0]["actions"].append("unlearn")
        selected = {"toolId": "brain.weights", "action": "unlearn", "arguments": {"target": "synthetic selected topic"}}
        owner._materialize_internal_action.return_value = selected
        self.assertEqual(materialize_weight_evolution(owner, schemas, "", "state"), selected)
        selected["arguments"] = {"objective": "not a selected target"}
        self.assertIsNone(materialize_weight_evolution(owner, schemas, "", "state"))

    def test_missing_objective_or_inspection_cannot_masquerade_as_rsi(self):
        for selected in [{"toolId": "brain.weights", "action": "assist", "arguments": {}},
                         {"toolId": "brain.weights", "action": "inspect", "arguments": {"objective": "x"}},
                         {"toolId": "system.shell", "action": "run", "arguments": {"objective": "x"}}]:
            owner = self.owner(); owner._materialize_internal_action.return_value = selected
            self.assertIsNone(materialize_weight_evolution(owner, self.schemas(), "", None))

    def test_explicit_old_source_request_is_not_reinterpreted(self):
        owner = self.owner()
        owner._literal_tool_route_arguments.return_value = {"objective": "Grow", "candidateKind": "architecture"}
        schemas = self.schemas() + [{"id": "source.self-modify", "grant": "ask", "actions": ["propose"]}]
        self.assertIsNone(materialize_weight_evolution(owner, schemas, "explicit source data", None))
        owner._materialize_internal_action.assert_not_called()

    def test_actual_action_selector_emits_weight_rsi_with_exact_arguments(self):
        import torch
        from omni_core.brain import AdaptiveBrain
        from omni_core.model import ACTION_KINDS
        owner = object.__new__(AdaptiveBrain)
        owner.config = SimpleNamespace(recursive_improvement=True)
        owner._assembly_argument_view = Mock(return_value={})
        values = torch.full((1, len(ACTION_KINDS)), -8.)
        values[0, ACTION_KINDS.index("evolve")] = 12.
        selected = {"toolId": "brain.weights", "action": "assist", "arguments": {"objective": "Resolve looping"}}
        with patch("omni_core.weight_space_actions.materialize_weight_evolution", return_value=selected):
            _, actions = owner._select_structured_actions(values, schemas=self.schemas(), input_text="",
                assembly_ids=[], organic_state={})
        self.assertEqual(actions[0]["kind"], "evolve")
        self.assertEqual(actions[0]["toolId"], "brain.weights")
        self.assertEqual(actions[0]["arguments"], {"objective": "Resolve looping"})

    def test_curriculum_keeps_reads_tools_and_direct_writes_rsi(self):
        from omni_core.ground_up import _expected_action_kind
        from omni_core.capability_rehearsal import _trajectory_expected_kind
        records = {action: _expected_action_kind("brain.weights", action) for action in ("inspect", "assist", "propose", "unlearn")}
        self.assertEqual(records, {"inspect": "tool", "assist": "evolve", "propose": "evolve", "unlearn": "evolve"})
        for action, kind in records.items():
            self.assertEqual(_trajectory_expected_kind("brain.weights", action), kind)


if __name__ == "__main__":
    unittest.main()
