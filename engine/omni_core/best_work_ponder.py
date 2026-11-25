"""Optional, private same-brain alternatives at a native Ponder boundary."""
from __future__ import annotations

import math
from uuid import uuid4

from .best_work import run_best_work, exploration_target
from .chat_branch_steering import begin_branch_steering
from .chat_self_wait import self_wait_requested
from .offload import NeuralStateResourcePause


class _PonderAlternative:
    def __init__(self, spec, evaluate, directions, announce):
        self.spec, self.evaluate, self.read_directions, self.announce = spec, evaluate, directions, announce
        self.done = False
        self.directions = ()
        self.bias, self.trace = None, None
        self.log_probabilities = []  # Latent work never counts as text tokens.
        self.mean_log_probability = None

    def refine(self, directions):
        self.announce(self.spec.index, 0)
        self.bias, self.trace = self.evaluate(self.spec, directions,
            lambda frame: self.announce(self.spec.index, frame.get("passes", 0)))
        self.directions = directions
        action = self.trace.get("continuationAction")
        score = self.trace.get("continuationScores", {}).get(action)
        self.mean_log_probability = (math.log(score) if type(score) in (int, float) and 0. < score <= 1. else None)
        self.done = True

    @property
    def completed(self):
        return self.trace is not None and self.trace.get("completed") is True

    def advance(self):
        self.refine(self.read_directions(self.spec.index))
        passes = self.trace.get("passes", 0)
        return {"step": passes if type(passes) is int and passes >= 0 else 0, "internal": True}

    def close(self):
        self.bias, self.trace = None, None


def search_ponder_alternatives(*, turn_id, phase, seed, entropy, branch_budget,
                              resource_policy, estimated_branch_bytes, evaluate,
                              cancel_check=None, steer_check=None, suspend_check=None,
                              progress=None, manual=False):
    """Compare real native Ponder continuations without publishing or acting.

    ``evaluate(spec, directions, report_progress)`` runs the same owner's private latent Ponder
    loop without world or action callbacks. It returns (bias, trace); no text
    is generated or invented. The caller alone may use the selected bias to
    continue its live run. A pending Pause remains the ordinary Ponder owner's
    responsibility; a speculative latent alternative is never checkpointed.
    """
    budget = min(branch_budget, 3)
    entropy = max(.25, entropy) if manual else entropy
    if not exploration_target(entropy, budget):
        return None
    if type(estimated_branch_bytes) is not int or estimated_branch_bytes < 1:
        raise ValueError("Best Work Ponder requires a bounded branch reservation")

    cancelled = cancel_check or (lambda: False)
    steered = steer_check or (lambda: False)
    suspended = suspend_check or (lambda: False)

    def yield_to_live_owner():
        return suspended() or self_wait_requested()

    if cancelled() or steered() or yield_to_live_owner():
        return None
    episode_id = "ponder-" + uuid4().hex
    episode = begin_branch_steering(episode_id)
    read_directions = episode.directions if episode is not None else (lambda _: ())
    ready, passes = {}, {}
    last_frame = None

    def publish(frame):
        nonlocal last_frame
        frame = {key: value for key, value in frame.items() if value is not None}
        branches = [{**{key: value for key, value in row.items() if key != "text"},
                     **({"passes": passes[row["index"]]} if row["index"] in passes else {})} for row in frame["branches"]]
        extra = {}
        if frame.get("stopReason") == "self-wait" and suspended():
            extra["stopReason"] = "suspended"
        picked = frame.get("selectedBranch")
        if picked is not None and ready[picked][1]["trace"].get("completed") is not True:
            # All optional alternatives were incomplete. Keep their evidence
            # visible, but don't report a successful selected Ponder result.
            next(row for row in branches if row["index"] == picked)["state"] = "discarded"
            frame = {key: value for key, value in frame.items() if key != "selectedBranch"}
            extra["stopReason"] = "ponder-incomplete"
        last_frame = {**frame, **extra, "branches": branches,
            "concurrency": "owner-serialized-native-activity"}
        if progress is not None:
            progress(last_frame)

    def announce(index, count):
        if type(count) is not int or count < 0:
            return
        if passes.get(index) == count:
            return
        passes[index] = count
        if progress is not None and last_frame is not None and last_frame["active"]:
            # Each latent attempt can spend time inside its existing loop.
            # Publish that it actually started without emitting private prose.
            progress({**last_frame, "branch": index, "ordinary": index == 0,
                "completedBranches": max(len(ready), last_frame["completedBranches"]),
                "branches": [{**row, **({"passes": passes[row["index"]]} if row["index"] in passes else {}),
                              "state": "running" if row["index"] == index else
                              ("ready" if row["index"] in ready else row["state"])}
                             for row in last_frame["branches"]]})

    def start(spec):
        session = _PonderAlternative(spec, evaluate, read_directions, announce)
        if episode is not None and not episode.add_branch(spec.index):
            raise RuntimeError("Best Work Ponder steering closed before branch admission")
        try:
            lease = resource_policy.reserve_ram(estimated_branch_bytes, "Best Work private Ponder alternative")
        except NeuralStateResourcePause:
            if episode is not None:
                episode.remove_branch(spec.index)
            if spec.ordinary:
                raise
            return None
        return session, None, lease.release

    def result_fields(session):
        # Use the other's actual learned action only as an agreement key.
        # The common scorer combines agreement with this action's likelihood.
        return {"text": session.trace.get("continuationAction") or "", "bias": session.bias,
            "trace": session.trace, "directions": session.directions}

    def finish(spec, session, _metadata):
        count = session.trace.get("passes")
        if type(count) is int and count >= 0:
            passes[spec.index] = count
        result = {**result_fields(session),
            "structuralChecks": [{"kind": "completed-native-ponder", "passed": session.completed}]}
        ready[spec.index] = (session, result)
        return result

    def seal_steering():
        if episode is None:
            return
        while not (cancelled() or steered() or yield_to_live_owner()):
            revision = episode.revision
            # A direction accepted while a different branch was thinking
            # still applies to already-computed rows before they are scored.
            for index, (session, result) in ready.items():
                if cancelled() or steered() or yield_to_live_owner():
                    return
                directions = episode.directions(index)
                if directions == session.directions:
                    continue
                session.refine(directions)
                result.update(**result_fields(session), meanLogProbability=session.mean_log_probability,
                    verification={"checks": [{"kind": "completed-native-ponder", "passed": session.completed}],
                        "status": "structurally-valid" if session.completed else "failed", "correctnessProven": False})
            if episode.finish(expected_revision=revision):
                return

    try:
        result = run_best_work(seed=seed, ordinary_temperature=.65, normalized_entropy=entropy,
            exploration_budget=budget, start=start, finish=finish, cancelled=cancelled, steered=steered,
            quiet_wait=yield_to_live_owner, episode_id=episode_id, progress=publish if progress is not None else None,
            before_selection=seal_steering)
        if result.get("best_work_cleanup_error") is not None:
            error = result["best_work_cleanup_error"]
            error.best_work_retirement_owner = result["best_work_retirement_owner"]
            raise error
        if result["interrupted"] is not None:
            return None
        chosen = result["candidates"][result["selected"]]
        if chosen["trace"].get("completed") is not True:
            return None
        return {"bias": chosen["bias"], "trace": {**chosen["trace"], "bestWorkEpisodeId": episode_id,
            "bestWorkPhase": phase, "bestWorkTurnId": turn_id}, "seed": chosen["seed"],
            "directions": chosen["directions"], "episodeId": episode_id}
    except NeuralStateResourcePause as error:
        if getattr(error, "best_work_retirement_owner", None) is not None:
            raise
        return None
    finally:
        ready.clear()  # Break the callback cycle; discarded biases must not wait on GC.
        if episode is not None:
            episode.retire()
