"""Best Work checkpoints inside the original, selected Ponder invocation."""
from __future__ import annotations

import math

from torch.nn import functional as F

from .best_work_feedback import BEST_WORK_ENDED, best_work_feedback_bias, defer_best_work_feedback
from .best_work_ponder import search_ponder_alternatives
from .best_work_tool import selected_best_work_tool
from .chat_self_wait import self_wait_requested
from .offload import NeuralStateResourcePause


class PonderBestWorkControl:
    def __init__(self, brain, turn_id, action_id, schemas, options):
        self.brain, self.turn_id, self.action_id = brain, turn_id, action_id
        self.schemas, self.options = schemas, options
        self.manual_attempted = False
        self.final_bias = None
        self.did_search = self.exit_checked = self.feedback_pending = False
        self._retired_without_winner = self._feedback_deferred = False

    def _tool_selected(self, refined):
        return selected_best_work_tool(getattr(self.brain.decoder, "tool_route_head", None), refined, self.schemas)

    def _feedback(self, value, message):
        updated = best_work_feedback_bias(self.brain, value, message)
        if updated is None and message == BEST_WORK_ENDED:
            defer_best_work_feedback(self.brain)
        return value if updated is None else updated

    def _search(self, phase, logits, value, *, manual=False):
        self._retired_without_winner = self._feedback_deferred = False
        if not self.brain.config.best_work_enabled:
            return None
        probabilities = F.softmax(logits.detach().float(), dim=-1)
        entropy = float((-(probabilities * probabilities.clamp_min(1e-45).log()).sum(dim=-1)).mean()) / math.log(probabilities.shape[-1])
        confidence = self.options.get("confidence")

        def evaluate(specification, directions, report_progress):
            bias = value
            for _, text in directions:
                refined = best_work_feedback_bias(self.brain, bias, text)
                if refined is None:
                    # Never score a branch as steered if its accepted input
                    # could not fit the native observation allocation.
                    raise NeuralStateResourcePause("Best Work Ponder direction could not be applied", {"paused": True})
                bias = refined
            explicitly_ended = False

            def manual_toggle(_logits, refined):
                nonlocal explicitly_ended
                if not self._tool_selected(refined):
                    return None
                explicitly_ended = True
                return refined, True

            adjusted, trace = self.brain._native_pre_speech_ponder(bias, bias,
                seed=specification.seed, confidence=float(probabilities.max()) if confidence is None else confidence,
                noise=self.options["noise"] * (1.0 if specification.ordinary else specification.temperature),
                cancel_check=self.options.get("cancel_check"), steer_check=self.options.get("steer_check"),
                suspension_check=self.options.get("suspension_check"),
                progress_callback=report_progress if self.options.get("progress_callback") is not None else None,
                best_work_control=manual_toggle if manual else None)
            return adjusted, {**trace, "bestWorkExplicitEnd": explicitly_ended}

        terminal = {}
        opened = False
        outward = self.options.get("progress_callback")
        def progress(frame):
            nonlocal opened
            opened = opened or frame.get("admittedBranches", 0) > 0
            if not frame["active"]:
                terminal.update(frame)
            if outward is not None:
                outward(frame)

        try:
            result = search_ponder_alternatives(turn_id=self.turn_id, phase=f"{self.action_id}-{phase}",
                seed=self.options["seed"], entropy=entropy, branch_budget=self.brain.config.best_work_exploration_branches,
                resource_policy=self.brain.resource_policy, estimated_branch_bytes=65536 + value.numel() * value.element_size() * 12,
                evaluate=evaluate, cancel_check=self.options.get("cancel_check"), steer_check=self.options.get("steer_check"),
                suspend_check=self.options.get("suspension_check"), progress=progress, manual=manual)
        except BaseException:
            if opened:
                # The episode ended, even if its last owner could not close.
                # Deliver the cue at the next admitted frontier, not in the
                # failing copy/cleanup path and never on a rejected start.
                defer_best_work_feedback(self.brain)
            raise
        if result is None and terminal.get("admittedBranches", 0) > 0:
            self._retired_without_winner = True
            if terminal.get("stopReason") in {"cancelled", "steered", "self-wait", "suspended"}:
                defer_best_work_feedback(self.brain)
                self._feedback_deferred = True
        return result

    def after_tool_result(self, logits, value):
        """Compare latent next steps for this real result, without a Ponder action."""
        result = self._search("post-tool", logits, value)
        if result is None:
            if self._retired_without_winner and not self._feedback_deferred:
                defer_best_work_feedback(self.brain)
            return None
        for name in ("cancel_check", "steer_check"):
            check = self.options.get(name)
            if check is not None and check():
                defer_best_work_feedback(self.brain)
                return None
        if self_wait_requested():
            defer_best_work_feedback(self.brain)
            return None
        suspended = self.options.get("suspension_check")
        if suspended is not None and suspended():
            # Keep the actual selection, but do not compute its end notice
            # when the same turn is already transferring its live frontier.
            defer_best_work_feedback(self.brain)
            return result["bias"]
        return self._feedback(result["bias"], BEST_WORK_ENDED)

    def at_entry(self, value):
        if not self.brain.config.best_work_enabled:
            return value
        result = self._search("enter", self.brain.decoder.internal_action_policy(value), value)
        if result is None:
            return self._feedback(value, BEST_WORK_ENDED) if self._retired_without_winner and not self._feedback_deferred else value
        self.did_search = True
        return self._feedback(result["bias"], BEST_WORK_ENDED)

    def at_exit(self, logits, value):
        self.exit_checked = True
        if not self.manual_attempted:
            result = self._search("exit", logits, value)
            if result is not None:
                self.did_search = self.feedback_pending = True
                self.final_bias = value = result["bias"]
            elif self._retired_without_winner and not self._feedback_deferred:
                self.feedback_pending = True
        return value

    def at_pass(self, logits, value):
        if self.manual_attempted or not self._tool_selected(value):
            return None
        self.manual_attempted = True
        if not self.brain.config.best_work_enabled:
            return self._feedback(value, "Best Work is disabled. Continue normally."), False
        result = self._search("manual", logits, value, manual=True)
        if result is None:
            if self._feedback_deferred:
                return value, False
            return self._feedback(value, BEST_WORK_ENDED if self._retired_without_winner
                else "Best Work could not start. Continue normally."), False
        self.did_search = True
        refined = result["bias"]
        if result["trace"].get("bestWorkExplicitEnd"):
            return self._feedback(refined, BEST_WORK_ENDED), False
        self.feedback_pending = True
        return refined, True

    def result(self, value):
        value = self.final_bias if self.final_bias is not None else value
        if not self.feedback_pending:
            return value
        self.feedback_pending = False
        return self._feedback(value, BEST_WORK_ENDED)
