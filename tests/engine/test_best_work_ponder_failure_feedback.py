"""An already opened Ponder cohort must retire with its end cue on faults."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core.best_work_feedback import take_pending_best_work_feedback
from omni_core.best_work_ponder_control import PonderBestWorkControl
from tests.engine import test_best_work_chat_integration as chat_case


class PonderFailureFeedbackTests(unittest.TestCase):
    def test_opened_manual_or_automatic_ponder_keeps_its_end_cue_after_fault(self):
        for manual in (False, True):
            with self.subTest(manual=manual):
                cue = torch.tensor([[1.0, 0.0]])
                next_cue = torch.tensor([[0.0, 1.0]])
                brain = SimpleNamespace(config=SimpleNamespace(best_work_enabled=True, best_work_exploration_branches=2),
                    decoder=SimpleNamespace(internal_action_policy=lambda _value: cue), resource_policy=object())
                controller = PonderBestWorkControl(brain, "turn", "ponder", {}, {"seed": 19})
                fault = OSError("Retained Ponder candidate could not be closed")

                def fail_opened_cohort(**options):
                    self.assertEqual(options["manual"], manual)
                    options["progress"]({"active": True, "admittedBranches": 2})
                    raise fault

                with patch.object(controller, "_tool_selected", return_value=manual), \
                        patch("omni_core.best_work_ponder_control.search_ponder_alternatives", side_effect=fail_opened_cohort), \
                        patch("omni_core.best_work_feedback.best_work_feedback_bias", return_value=next_cue) as encode:
                    with self.assertRaises(OSError) as raised:
                        if manual:
                            controller.at_pass(cue, cue)
                        else:
                            controller.at_entry(cue)
                    self.assertIs(raised.exception, fault)
                    encode.assert_not_called()
                    self.assertIs(take_pending_best_work_feedback(brain, cue), next_cue)
                    encode.assert_called_once_with(brain, cue)
                    self.assertIs(take_pending_best_work_feedback(brain, cue), cue)

    def test_fault_defers_text_end_cue_only_after_a_candidate_was_opened(self):
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                case = chat_case.Fixture()
                fault = OSError("Best Work candidate copy refused")

                def fail(**options):
                    if not admitted:
                        raise fault
                    spec = SimpleNamespace(index=0, seed=7, ordinary=True, temperature=0.65)
                    session, _metadata, release = options["start"](spec)
                    try:
                        raise fault
                    finally:
                        session.close()
                        release()

                case.scope["run_best_work"] = fail
                with self.assertRaises(OSError) as raised:
                    case.call()
                self.assertIs(raised.exception, fault)
                self.assertEqual(case.feedback, [("deferred",)] if admitted else [])
                self.assertEqual(case.dispatched, [])
