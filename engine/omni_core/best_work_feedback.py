"""Transient native observations from the owner of a Best Work episode."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .offload import NeuralStateResourcePause


BEST_WORK_ENDED = "Best Work ended. Continue normally."
_PENDING = "_pending_best_work_end_feedback"


def best_work_feedback_bias(brain, value, message=BEST_WORK_ENDED):
    """Read-only model input, not a prompt byte, tool result, or learning item."""
    try:
        with torch.no_grad(), brain.resource_policy.reserve_ram(
                131072 + len(message.encode("utf-8")) * 128, "Best Work internal observation"):
            cue = brain._idea_model_vector(brain.memory.vector_for_text(message))
            return brain.idea_adapter(F.normalize(value + cue, dim=-1)).detach()
    except NeuralStateResourcePause:
        return None


def defer_best_work_feedback(brain):
    # Stop and quiet must not do more model work. Coalesce their same fixed
    # cue until this loaded brain has a real, admitted cognition frontier.
    brain.__dict__[_PENDING] = True


def has_pending_best_work_feedback(brain):
    return brain.__dict__.get(_PENDING) is True


def take_pending_best_work_feedback(brain, value):
    if not has_pending_best_work_feedback(brain):
        return value
    updated = best_work_feedback_bias(brain, value)
    if updated is None:
        return value
    del brain.__dict__[_PENDING]
    return updated


class BestWorkEndFeedback:
    """One selected text episode; never active on its speculative candidates."""
    def __init__(self, brain, delivered=False):
        if type(delivered) is not bool:
            raise ValueError("invalid Best Work end-feedback continuation")
        self.brain, self.delivered = brain, delivered

    def apply(self, value):
        if self.delivered or value is None:
            return None
        updated = best_work_feedback_bias(self.brain, value)
        self.delivered = updated is not None
        return updated

    def finish(self, value, *, interrupted=False):
        already_delivered = self.delivered
        if already_delivered and (interrupted or not has_pending_best_work_feedback(self.brain)):
            return True
        if not interrupted:
            # A finished answer has no next speech sample to condition. Give
            # the observation to the same native action head read-only, after
            # validating the chosen answer. Do not select/dispatch its logits.
            try:
                updated = best_work_feedback_bias(self.brain, value) if already_delivered else self.apply(value)
                if updated is not None:
                    with torch.no_grad():
                        self.brain.decoder.internal_action_policy(updated)
                    # A fixed end notice already owed at this same frontier
                    # is satisfied by this read, not repeated on the next turn.
                    self.brain.__dict__.pop(_PENDING, None)
                    return True
            except NeuralStateResourcePause:
                self.delivered = already_delivered
        defer_best_work_feedback(self.brain)
        return already_delivered


def finish_text_best_work_feedback(brain, value, activity=None, *, interrupted=False):
    finish = getattr(activity, "finish_best_work_feedback", None)
    if finish is None:
        finish = BestWorkEndFeedback(brain).finish
    return finish(value, interrupted=interrupted)
