"""Same-brain search alternatives, never a replacement for the ordinary branch."""
from __future__ import annotations

from .residual_loop import decoder_layer_loop_policy


def best_work_layer_loop_policy(decoder, specification):
    """Keep ordinary/even branches intact; refine odd exploratory branches.

    Existing entropy and resource admission still decide how many candidates
    exist. A shallow native decoder without a genuine middle window is not
    relabeled as looped. There is no additional learned model or weight set.
    """
    if (type(specification.index) is not int or not 0 <= specification.index <= 16
            or type(specification.ordinary) is not bool
            or specification.ordinary != (specification.index == 0)):
        raise ValueError("Best Work loop policy lost its branch identity")
    if specification.ordinary or specification.index % 2 == 0:
        return None
    return decoder_layer_loop_policy(decoder, {
        "version": 1, "method": "anchored-euler", "steps": 2, "width": 4,
        "anchor": .5, "cache": "first", "integrationTime": 1,
    })
