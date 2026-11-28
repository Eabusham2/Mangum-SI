"""Apply only the original managed Connected Mini turn's Best Work settings."""
from __future__ import annotations

from contextlib import contextmanager
import math


def require_mini_connected_best_work(value):
    if (type(value) is not dict or set(value) != {"enabled", "explorationBranches"}
            or type(value["enabled"]) is not bool or type(value["explorationBranches"]) is not int
            or not 1 <= value["explorationBranches"] <= 16):
        raise ValueError("Connected Mini Best Work requires its closed enabled/branch settings")
    return value


def mini_connected_best_work_settings(brain):
    return require_mini_connected_best_work({"enabled": brain.config.best_work_enabled,
        "explorationBranches": brain.config.best_work_exploration_branches})


@contextmanager
def use_mini_connected_best_work(brain, output, settings):
    if settings is None:
        yield
        return
    from .chat_output_custody import require_chat_output_request

    settings = require_mini_connected_best_work(settings)
    mount = getattr(brain, "_mini_connected_mount", None)
    if (mount is None or mount.retiring or output is None or output.brain is not brain or output.root is not brain
            or output.worker is not mount.request.worker or mount.checkpoint.decoder is not brain.decoder):
        raise ValueError("Connected Mini Best Work needs the original managed loaded turn")
    require_chat_output_request(output)
    mount.require_owner()
    originals = []
    for config in (brain.config, brain.decoder.config):
        if any(prior[0] is config for prior in originals):
            continue
        temperature = config.temperature
        if settings["enabled"] and (type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 < temperature <= .95):
            raise ValueError("Connected Mini Best Work needs a compatible original sampling temperature")
        originals.append((config, config.best_work_enabled, config.best_work_exploration_branches))
    try:
        for config, _, _ in originals:
            config.best_work_enabled = settings["enabled"]
            config.best_work_exploration_branches = settings["explorationBranches"]
        yield
    finally:
        for config, enabled, branches in originals:
            config.best_work_enabled, config.best_work_exploration_branches = enabled, branches
