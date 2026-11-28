"""Constructor-free Root history contract; unrun under the static-only scope."""
from copy import deepcopy

import pytest

from omni_core.mini_connected_expert_growth_state import (
    advance_mini_connected_expert_growth, checked_mini_connected_expert_growth,
)


def _wire():
    return {"format": "omni-mini-connected-expert-growth", "version": 1, "noveltyStreak": 2,
            "regions": [{"parentRootSha256": "a" * 64, "retainedExpertCount": 1},
                        {"parentRootSha256": "b" * 64, "retainedExpertCount": 3}],
            "births": [{"regionIndex": 1, "expertIndex": 3, "evidenceSha256": "d" * 64}]}


def test_exact_retained_frontiers_and_one_append():
    old = checked_mini_connected_expert_growth(_wire(), parent_roots=("a" * 64, "b" * 64), retained_counts=(1, 3))
    assert old.current_counts == (1, 4)
    new = advance_mini_connected_expert_growth(old, novelty_streak=0, birth=(0, "f" * 64))
    assert new.current_counts == (2, 4)
    assert new.to_wire()["births"] == _wire()["births"] + [{"regionIndex": 0, "expertIndex": 1, "evidenceSha256": "f" * 64}]


@pytest.mark.parametrize("damage", ["wrong-parent", "invented-retained", "skipped-ordinal", "reuse-event", "boolean-streak"])
def test_inexact_growth_never_grants_an_overlay(damage):
    value = deepcopy(_wire())
    if damage == "wrong-parent": value["regions"][0]["parentRootSha256"] = "e" * 64
    elif damage == "invented-retained": value["regions"][0]["retainedExpertCount"] = 2
    elif damage == "skipped-ordinal": value["births"][0]["expertIndex"] = 4
    elif damage == "reuse-event": value["births"].append({"regionIndex": 1, "expertIndex": 4, "evidenceSha256": "d" * 64})
    else: value["noveltyStreak"] = True
    with pytest.raises(ValueError, match="Connected Mini"):
        checked_mini_connected_expert_growth(value, parent_roots=("a" * 64, "b" * 64), retained_counts=(1, 3))
