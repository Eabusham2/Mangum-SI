from copy import deepcopy

import pytest

from omni_core import autonomous_practice as practice
from omni_core.autonomous_practice_tasks import create_owner_practice_contract
from omni_core.registered_geometry_holdouts import load_registered_geometry_holdouts
from tests.engine import test_nap_development as fixtures


def _prepared(training_input, *, filename="config.json"):
    def row(seed, config):
        family = "owner-config-checklist"
        case = {"instruction": "Write a checklist of required settings.", "inputs": {filename: config},
                "expectedOutputs": {"checklist.md": "- [ ] Keep the settings for case " + str(seed)}}
        contract = create_owner_practice_contract(seed, family, case)
        return {"family": family, "seed": seed, "ownerCase": case, "contractSha256": contract.digest}

    value = {"format": practice.METHOD, "version": practice.OWNER_TASK_VERSION,
             "trainingTasks": [row(1, training_input)],
             "holdoutTasks": [row(2, '{"label":"private holdout A"}'), row(3, '{"label":"private holdout B"}')],
             "recipe": {"temperature": 1., "gammaTurn": 1., "baseline": 0., "maxArgumentBytes": 512,
                        "runbookTokens": 384, "reviewTokens": 16, "creditMethod": "turn-boundary-monte-carlo-reinforce",
                        "noCritic": True}}
    return {**value, "manifestSha256": practice._sha(value)}


@pytest.mark.parametrize("registered_text", ["final token target", "final tool context", "final image condition"])
def test_registered_holdout_cannot_be_reused_as_a_practice_json_value(registered_text):
    case = fixtures.NapDevelopmentTests()
    case.setUp()
    try:
        geometry = load_registered_geometry_holdouts(case.engine)
        ordinary = _prepared('{"label":"unrelated practice material"}')
        practice.require_practice_geometry_independence(ordinary, geometry, case.policy)
        reused = _prepared('{"label":"' + registered_text + '"}')
        with pytest.raises(ValueError, match="overlaps registered"):
            practice.require_practice_geometry_independence(reused, geometry, case.policy)
        log = _prepared('{"label":"first log record"}\n{"label":"' + registered_text + '"}\n', filename="events.ndjson")
        with pytest.raises(ValueError, match="overlaps registered"):
            practice.require_practice_geometry_independence(log, geometry, case.policy)
        altered = deepcopy(ordinary)
        altered["trainingTasks"][0]["seed"] += 1
        with pytest.raises(ValueError):
            practice.require_practice_geometry_independence(altered, geometry, case.policy)
        case.assert_no_pending()
    finally:
        case.doCleanups()
