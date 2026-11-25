"""Ephemeral, owner-bound directions for an active Best Work episode.

Directions are text only. Admitting one never starts a turn, stops the actual
reply, publishes private activity, or grants permission to carry out a tool.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import re


_CURRENT = ContextVar("omni_chat_branch_steering", default=None)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MAX_DIRECTIONS = 24
_MAX_BYTES = 4096


def check_id(value):
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def check_index(value):
    return type(value) is int and 0 <= value <= 16


def checked_direction_text(text):
    if (not isinstance(text, str) or len(text) > _MAX_BYTES or not text.strip()
            or "\0" in text or len(text.encode("utf-8")) > _MAX_BYTES):
        raise ValueError("invalid Best Work direction text")
    return text


def checked_branch_steer(params):
    fields = {"brainId", "streamId", "episodeId", "text"}
    if (set(params) not in (fields, fields | {"branchIndex"})
            or any(not check_id(params[key]) for key in ("brainId", "streamId", "episodeId"))
            or "branchIndex" in params and not check_index(params["branchIndex"])):
        raise ValueError("invalid Best Work direction target")
    return params["episodeId"], params.get("branchIndex"), checked_direction_text(params["text"])


def checked_retained_broadcasts(values, prior_admissions):
    if (type(prior_admissions) is not int or not 0 <= prior_admissions <= _MAX_DIRECTIONS
            or type(values) not in (list, tuple) or len(values) > prior_admissions):
        raise ValueError("invalid saved Best Work broadcast history")
    return tuple(checked_direction_text(text) for text in values)


class BranchSteeringEpisode:
    def __init__(self, episode_id, lock, *, prior_admissions=0):
        if type(prior_admissions) is not int or not 0 <= prior_admissions <= _MAX_DIRECTIONS:
            raise ValueError("invalid Best Work direction admission count")
        self.episode_id, self._lock = episode_id, lock
        self._prior_admissions = prior_admissions
        self._branches, self._messages = set(), []
        self._revision = 0
        self._sealed = False

    @property
    def revision(self):
        with self._lock:
            return self._revision

    def add_branch(self, index):
        """Bind an index before reporting it live. Broadcasts need no requeue."""
        if not check_index(index):
            raise ValueError("invalid Best Work branch index")
        with self._lock:
            if self._sealed:
                return False
            self._branches.add(index)
            return True

    def remove_branch(self, index):
        with self._lock:
            self._branches.discard(index)

    def directions(self, index):
        """Return the ordered direction history, including this episode's broadcasts."""
        with self._lock:
            return tuple((revision, text) for revision, target, text, _ in self._messages
                         if target is None or target == index)

    def broadcasts(self):
        with self._lock:
            return tuple(text for _, target, text, _ in self._messages if target is None)

    def offer(self, branch, text, retain=None):
        with self._lock:
            if (self._sealed or branch is not None and branch not in self._branches
                    or self._prior_admissions + len(self._messages) >= _MAX_DIRECTIONS):
                return False
            allocation = retain() if retain is not None else None
            revision = self._revision + 1
            try:
                self._messages.append((revision, branch, text, allocation))
            except BaseException:
                if allocation is not None:
                    allocation.release()
                raise
            self._revision = revision
            return True

    def finish(self, expected_revision=None):
        """Seal admission at the candidate snapshot the owner will compare/replay."""
        with self._lock:
            if expected_revision is not None and self._revision != expected_revision:
                return False
            self._sealed = True
            return True

    def retire(self):
        with self._lock:
            self._sealed = True
            self._branches.clear()
            messages, self._messages = self._messages, []
        failure = None
        for _, _, _, allocation in messages:
            if allocation is not None:
                try:
                    allocation.release()
                except BaseException as error:
                    if failure is None:
                        failure = error
        if failure is not None:
            raise failure


@contextmanager
def bind_branch_steering(session, lock, *, owner_check):
    """Bind only the worker's actual chat session, also for native resume."""
    token = _CURRENT.set((session, lock, owner_check) if session is not None else None)
    try:
        yield
    finally:
        try:
            with lock:
                episode = session.best_work_episode if session is not None else None
                if episode is not None:
                    session.best_work_episode = None
            if episode is not None:
                episode.retire()
        finally:
            _CURRENT.reset(token)


def begin_branch_steering(episode_id, *, prior_admissions=0):
    if not check_id(episode_id):
        raise ValueError("invalid Best Work episode id")
    context = _CURRENT.get()
    if context is None:
        return None
    session, lock, owner_check = context
    with lock:
        if not owner_check():
            return None
        previous = session.best_work_episode
        if previous is not None and (not previous._sealed or previous.episode_id == episode_id):
            raise RuntimeError("a Best Work direction episode already owns this reply")
        episode = BranchSteeringEpisode(episode_id, lock, prior_admissions=prior_admissions)
        session.best_work_episode = episode
    if previous is not None:
        previous.retire()
    return episode


class DirectionSweep:
    """Count genuine pre-speech recomputes separately from a token position."""
    def __init__(self, coordinate=None):
        if coordinate is not None and (type(coordinate) not in (tuple, list) or len(coordinate) != 2
                or any(type(value) is not int or value < 0 for value in coordinate)):
            raise ValueError("invalid Best Work direction coordinate")
        self.coordinate = None if coordinate is None else tuple(coordinate)

    def at(self, step):
        if self.coordinate is None or self.coordinate[0] != step:
            self.coordinate = (step, 0)
        return self.coordinate

    def recompute(self, step):
        self.coordinate = (step, self.at(step)[1] + 1)


def attach_selected_directions(activity, blend, *, directions=(), checkpoint=None):
    if checkpoint is not None:
        if type(checkpoint) is not dict or set(checkpoint) != {"coordinate", "pending"}:
            raise ValueError("invalid Best Work direction continuation")
        directions = checkpoint["pending"]
    sweep = DirectionSweep(None if checkpoint is None else checkpoint["coordinate"])
    if type(directions) not in (list, tuple) or len(directions) > _MAX_DIRECTIONS * 2:
        raise ValueError("invalid Best Work selected directions")
    pending = []
    for direction in directions:
        if type(direction) not in (list, tuple) or len(direction) not in {2, 3}:
            raise ValueError("invalid Best Work selected direction")
        step, repeat, text = direction if len(direction) == 3 else (direction[0], 0, direction[1])
        if (type(step) is not int or type(repeat) is not int or step < 0 or repeat < 0 or not isinstance(text, str)
                or len(text) > _MAX_BYTES or len(text.encode("utf-8")) > _MAX_BYTES
                or pending and (step, repeat) < pending[-1][:2]):
            raise ValueError("invalid Best Work selected direction order or text")
        pending.append((step, repeat, text))
    if not pending:
        return
    previous_state = activity.suspension_state

    def apply(bias, step):
        location = sweep.at(step)
        changed = False
        while pending and pending[0][:2] <= location:
            bias = blend(pending[0][2], bias)
            pending.pop(0)
            changed = True
        return bias if changed else None

    activity.apply_best_work_directions = apply
    activity.recompute_best_work_directions = sweep.recompute
    activity.suspension_state = lambda: {**previous_state(), **({"bestWorkDirections": {
        "coordinate": sweep.coordinate, "pending": list(pending)}} if pending else {})}


def restore_selected_best_work_directions(brain, activity, checkpoint):
    if checkpoint is None:
        return
    import torch
    from torch.nn import functional as F
    def blend(text, bias):
        with torch.no_grad(), brain.resource_policy.reserve_ram(131072 + len(text.encode("utf-8")) * 128,
                                                                 "Best Work private human direction"):
            cue = brain._idea_model_vector(brain.memory.vector_for_text(text))
            return brain.idea_adapter(cue if bias is None else F.normalize(bias + cue, dim=-1)).detach()
    attach_selected_directions(activity, blend, checkpoint=checkpoint)
